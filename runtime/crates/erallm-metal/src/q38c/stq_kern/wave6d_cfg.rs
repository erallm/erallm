//! ADR-0003 Metal Wave 6D toggles (0-GPU testable): parsing, dependency / exclusion checks, and the pre-lock open
//! preflight. Both toggles default OFF and select kernels from the separate `wave6d_smat.metal` library:
//! - `ERALLM_METAL_WAVE6_K6_SMAT` (`0`): zero-K-barrier `64 x 128` 8-SG dense K6 prefill GEMM `k_stq_k6_smat_w6d`
//!   (replaces `k_stq_k6_mma_pf`); exclusive with `ERALLM_METAL_PREFILL_UNPACK_K6` / `ERALLM_METAL_WAVE6_DENSE_SMEM`.
//! - `ERALLM_METAL_WAVE6_MOE_SMAT` (`0`): `SMAT_RUN(1..8)` `64 x 128` 8-SG low-smem MoE MMA `k_stq_{egu,edn}_smat_w6d`
//!   (replaces `k_stq_{egu,edn}_mma_h_m32_w6`); requires `ERALLM_METAL_WAVE6_PF_MOE2048=1` (and so `PREFILL_MOE_HALF=1`).
//!
//! One open reads the two toggles once ([`w6d_preflight`]); later parses see them through [`pin_w6d`], and the
//! validated [`Wave6dCfg`] rides inside `wave2::Wave6aCfg::w6d` to `Scr::w6d` with no env reread. The diagnostic
//! `run::load_model` passes `WAVE6A_OFF` (Wave 6D OFF). `K6_SMAT=1` also bounds every 32-bit index at open.

use crate::model_cfg::ModelCfg;
use crate::wave2::{
    parse_flag_strict, Wave2Cfg, Wave6aCfg, ENV_MOE_HALF, ENV_UNPACK_K6, ENV_W6_DENSE_SMEM,
    ENV_W6_PF_MOE2048,
};

pub const ENV_W6D_K6_SMAT: &str = "ERALLM_METAL_WAVE6_K6_SMAT";
pub const ENV_W6D_MOE_SMAT: &str = "ERALLM_METAL_WAVE6_MOE_SMAT";

/// Validated per-open Wave 6D toggles (stored in `Wave6aCfg::w6d` and `Scr::w6d`; never cached process-wide).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Wave6dCfg {
    /// `ERALLM_METAL_WAVE6_K6_SMAT=1`: `k_stq_k6_smat_w6d` replaces `k_stq_k6_mma_pf` on the M2 `*_pf` prefill.
    pub k6_smat: bool,
    /// `ERALLM_METAL_WAVE6_MOE_SMAT=1`: `k_stq_{egu,edn}_smat_w6d` replace the Wave 6A `MTILE = 32` MoE MMA.
    pub moe_smat: bool,
}

/// Both Wave 6D toggles unset (no `wave6d_smat.metal` compile, baseline / Wave 6A dispatch untouched).
pub const WAVE6D_OFF: Wave6dCfg = Wave6dCfg {
    k6_smat: false,
    moe_smat: false,
};

impl Wave6dCfg {
    /// Strict raw parse ([`parse_flag_strict`]: unset / `""` / `"0"` off, `"1"` on, no trimming).
    pub fn from_var_lookup(
        get: impl Fn(&str) -> Result<String, std::env::VarError>,
    ) -> Result<Self, String> {
        Ok(Self {
            k6_smat: parse_flag_strict(ENV_W6D_K6_SMAT, get(ENV_W6D_K6_SMAT))?,
            moe_smat: parse_flag_strict(ENV_W6D_MOE_SMAT, get(ENV_W6D_MOE_SMAT))?,
        })
    }

    /// Whether any Wave 6D toggle is set (`wave6d_smat.metal` is compiled only then).
    pub fn any(&self) -> bool {
        *self != WAVE6D_OFF
    }

    /// Exclusion / dependency checks against the Wave 2 + Wave 6A toggles of the same open (never a silent fallback).
    pub fn validate(&self, w2: &Wave2Cfg, w6a: &Wave6aCfg) -> Result<(), String> {
        if self.k6_smat && (w2.unpack_k6 || w6a.dense_smem) {
            return Err(format!(
                "{ENV_W6D_K6_SMAT}=1 conflicts with {ENV_UNPACK_K6}=1 / {ENV_W6_DENSE_SMEM}=1 (two K6 prefill paths)"
            ));
        }
        if self.moe_smat && !(w6a.pf_moe2048 && w2.moe_half) {
            return Err(format!(
                "{ENV_W6D_MOE_SMAT}=1 requires {ENV_W6_PF_MOE2048}=1 and {ENV_MOE_HALF}=1 (it replaces the Wave 6A MoE MMA)"
            ));
        }
        Ok(())
    }

    /// Both toggles need the M2 `*_pf` prefill: `pf_on == false` (env `Q38_PREFILL_PF=0`, or an off value the process
    /// `OnceLock` already latched when `latched`) is a config error.
    pub fn validate_pf(&self, pf_on: bool, latched: bool) -> Result<(), String> {
        if !self.any() || pf_on {
            return Ok(());
        }
        let flag = self.flag();
        let why = if latched {
            "this process already latched Q38_PREFILL_PF=0 (`prefill_pf_on` OnceLock); restart it"
        } else {
            "Q38_PREFILL_PF=0 would silently run the legacy kernels"
        };
        Err(format!("{flag}=1 requires the M2 `*_pf` prefill: {why}"))
    }

    /// The env name reported for this config (`K6_SMAT` first).
    pub fn flag(&self) -> &'static str {
        if self.k6_smat {
            ENV_W6D_K6_SMAT
        } else {
            ENV_W6D_MOE_SMAT
        }
    }
}

/// Env name of the toggle that needs batched prefill (`wave2::w6_require_batch` message): Wave 6A `PF_MOE2048` first
/// (unchanged Wave 6A wording), then Wave 6D, then `DENSE_SMEM`.
pub fn batch_flag(w6: &Wave6aCfg) -> &'static str {
    if w6.pf_moe2048 {
        ENV_W6_PF_MOE2048
    } else if w6.w6d.any() {
        w6.w6d.flag()
    } else {
        ENV_W6_DENSE_SMEM
    }
}

/// Pre-lock Wave 6D open check, run before `METAL_OPEN_LOCK` and `reap_quarantined_devices()`. Astra R1 M4: this is
/// the ONLY read of `ERALLM_METAL_WAVE6_{K6,MOE}_SMAT` in one open; the returned value is passed to the STQ metadata
/// check and the locked `open_cfg_w6_model` through [`pin_w6d`], so an env change after this point cannot bypass any
/// check. With a toggle set the full `wave2::open_cfg_w6` (exclusion, dependency, `Q38_PREFILL_PF` incl. `latched`,
/// `Q38_FUSE` / `Q38_MEGA` / `Q38_GDN`, SMAT chunk rows) must pass; KV capacity and model bounds are rechecked under the
/// lock. With both toggles unset only the two Wave 6D values are parsed (baseline / Wave 6A behaviour unchanged).
pub fn w6d_preflight(
    get: impl Fn(&str) -> Result<String, std::env::VarError>,
    base_m: usize,
    latched: Option<bool>,
) -> Result<Wave6dCfg, String> {
    let w6d = Wave6dCfg::from_var_lookup(&get)?;
    if w6d.any() {
        crate::wave2::open_cfg_w6(pin_w6d(w6d, get), base_m, usize::MAX, usize::MAX, latched)?;
    }
    Ok(w6d)
}

/// [`w6d_preflight`] on the process env and latched `Q38_PREFILL_PF`, as an open `Config` error.
pub fn w6d_preflight_metal(base_m: usize) -> erallm_runtime::Result<Wave6dCfg> {
    w6d_preflight(
        |k| std::env::var(k),
        base_m,
        crate::prefill::prefill_pf_latched(),
    )
    .map_err(erallm_runtime::RuntimeError::Config)
}

/// `get` with the two Wave 6D toggles pinned to `w6d` (never read from `get`): every later parse of the same open
/// (`w6_preflight_stq`, `open_cfg_w6_model`) sees exactly the preflight value.
pub fn pin_w6d(
    w6d: Wave6dCfg,
    get: impl Fn(&str) -> Result<String, std::env::VarError>,
) -> impl Fn(&str) -> Result<String, std::env::VarError> {
    let flag = |on: bool| Ok(if on { "1" } else { "0" }.to_string());
    move |k: &str| match k {
        ENV_W6D_K6_SMAT => flag(w6d.k6_smat),
        ENV_W6D_MOE_SMAT => flag(w6d.moe_smat),
        _ => get(k),
    }
}

/// [`pin_w6d`] over the process env (the Metal open path after [`w6d_preflight_metal`]).
pub fn pinned_env(w6d: Wave6dCfg) -> impl Fn(&str) -> Result<String, std::env::VarError> {
    pin_w6d(w6d, |k| std::env::var(k))
}

/// Smallest chunk rows the SMAT kernels run at: `sync_prof::pf_dispatch_eligible` needs `logical_mt > 6`.
pub const W6D_MIN_ROWS: usize = 7;

/// Largest chunk `wave2::plan_chunks_tail` can ever emit for `(chunk_m, tail_merge_max, cap)`: it merges only a
/// strict tail `tail < chunk_m` (`tail <= min(tail_merge_max, chunk_m - 1)`), bounded by `cap`.
pub fn w6d_max_chunk_rows(chunk_m: usize, tail_merge_max: usize, cap: usize) -> usize {
    let max_tail = tail_merge_max.min(chunk_m.saturating_sub(1));
    chunk_m.saturating_add(max_tail).min(cap).max(chunk_m)
}

/// Astra R1 M3 / R2 M3: with a Wave 6D toggle set, the widest chunk `plan_chunks_tail` can actually emit must reach
/// the M2 `*_pf` dispatch (`M >= 7`); otherwise every prompt would silently run the replaced kernels. Short tails and
/// decode / spec steps (`M <= 6`) inside a valid session keep their small-M routes.
pub fn w6d_require_rows(
    w6: &Wave6aCfg,
    chunk_m: usize,
    tail_merge_max: usize,
    cap: usize,
) -> Result<(), String> {
    if !w6.w6d.any() {
        return Ok(());
    }
    let max_m = w6d_max_chunk_rows(chunk_m, tail_merge_max, cap);
    if max_m >= W6D_MIN_ROWS {
        return Ok(());
    }
    Err(format!(
        "{}=1 needs prefill chunk rows >= {W6D_MIN_ROWS} (Wave 6D SMAT runs only on `*_pf` chunks of M > 6); \
         chunk={chunk_m} + tail_merge_max={tail_merge_max} reaches at most {max_m} rows and would silently run the \
         replaced kernels: raise --prefill-m / ERALLM_METAL_PREFILL_M or ERALLM_METAL_TAIL_MERGE_MAX",
        w6.w6d.flag()
    ))
}

/// One STQ dense K6 projection `(name, K, N, x_stride, y_stride, y_col_off)` computed in checked `u128` from raw
/// `ModelCfg` fields (zero `usize` products that could panic in debug or wrap in release; Astra R2 M1).
pub type DenseProj128 = (&'static str, u128, u128, u128, u128, u128);

/// Every STQ dense projection shape of `cfg` plus `max dense K`, all computed strictly in checked `u128`.
pub fn w6d_dense_projs_u128(cfg: &ModelCfg) -> Result<(Vec<DenseProj128>, u128), String> {
    let add = |what: &str, a: u128, b: u128| {
        a.checked_add(b)
            .ok_or_else(|| format!("{what} overflows u128"))
    };
    let mul = |what: &str, a: u128, b: u128| {
        a.checked_mul(b)
            .ok_or_else(|| format!("{what} overflows u128"))
    };
    let (d, sh, ne, topk) = (
        cfg.d as u128,
        cfg.sh_inter as u128,
        cfg.ne as u128,
        cfg.topk as u128,
    );
    let gdn_key = mul("GDN key", cfg.gdn_kh as u128, cfg.gdn_kd as u128)?;
    let gvd = mul("GDN out", cfg.gdn_vh as u128, cfg.gdn_vd_head as u128)?;
    let gch = add("GDN qkv", mul("2 * GDN key", 2, gdn_key)?, gvd)?;
    let gproj = add(
        "GDN proj",
        add("GDN proj", gch, gvd)?,
        mul("2 * gdn_vh", 2, cfg.gdn_vh as u128)?,
    )?;
    let qout = mul("attn out", cfg.qsa_qh as u128, cfg.qsa_hd as u128)?;
    let qq = mul("attn q", 2, qout)?;
    let qkv = mul("attn kv", cfg.qsa_kvh as u128, cfg.qsa_hd as u128)?;
    let qastr = add("attn stride", qq, mul("2 * attn kv", 2, qkv)?)?;
    let qvo = add("attn v col_off", qq, qkv)?;
    let ixd = mul(
        "indexer",
        add("indexer heads", cfg.idx_nh as u128, cfg.idx_kvh as u128)?,
        cfg.idx_hd as u128,
    )?;
    let rsh = add("shared stride", ne, mul("2 * sh_inter", 2, sh)?)?;
    let sh_up_off = add("shared up col_off", ne, sh)?;
    let sh_dn_off = mul("shared down col_off", topk, d)?;
    let pd = mul("shared down stride", add("pd_slots", topk, 1)?, d)?;
    let kmax = d.max(gvd).max(qout).max(sh);
    Ok((
        vec![
            ("GDN qkv", d, gch, d, gproj, 0),
            ("GDN z", d, gvd, d, gproj, gch),
            ("GDN out", gvd, d, gvd, d, 0),
            ("attn q", d, qq, d, qastr, 0),
            ("attn k", d, qkv, d, qastr, qq),
            ("attn v", d, qkv, d, qastr, qvo),
            ("attn out", qout, d, qout, d, 0),
            ("indexer", d, ixd, d, ixd, 0),
            ("shared gate", d, sh, d, rsh, ne),
            ("shared up", d, sh, d, rsh, sh_up_off),
            ("shared down", sh, d, sh, pd, sh_dn_off),
        ],
        kmax,
    ))
}

/// Astra R1 M1/M2 + R2 M1: every 32-bit index of `k_stq_h128_pre_pf` (`t * K`, `t * x_stride`, K-sliced
/// `(sl * M + t) * 1024 + off < M * K`) and `k_stq_k6_smat_w6d` (`OT * 48` row stride, ABI scalars, `y_col_off + N`) at
/// `m_cap` rows (the `stq_xp` / scratch rows incl. `Q38_BMAX`), checked strictly in `u128` for every STQ dense proj.
pub fn w6d_k6_bounds(cfg: &ModelCfg, m_cap: usize) -> Result<(), String> {
    const U32: u128 = u32::MAX as u128;
    let m = m_cap as u128;
    let fail = |what: String| {
        Err(format!(
            "{ENV_W6D_K6_SMAT}=1: {what} at {m_cap} prefill scratch rows exceeds the 32-bit MSL index range; lower \
             the chunk / Q38_BMAX or disable {ENV_W6D_K6_SMAT}"
        ))
    };
    if m > U32 {
        return fail("ABI scalar M".to_string());
    }
    let (projs, kmax) = match w6d_dense_projs_u128(cfg) {
        Ok(v) => v,
        Err(e) => return fail(e),
    };
    for (what, k, n, xs, ys, yo) in projs {
        let (it, ot) = (k / 16, n / 16);
        let raw = [
            ("IT", it),
            ("OT", ot),
            ("K", k),
            ("N", n),
            ("x_stride", xs),
            ("y_stride", ys),
            ("y_col_off", yo),
        ];
        if let Some((name, v)) = raw.iter().find(|(_, v)| *v > U32) {
            return fail(format!("{what} {name} = {v}"));
        }
        // Every scalar above is <= u32::MAX, so every derived sum / product below stays < 2^70 << u128::MAX.
        let derived = [
            ("y_col_off + N", yo + n),
            ("OT * 48 (trellis row stride)", ot * 48),
            ("M * K (x_prep)", m * k),
            ("M * x_stride", m * xs),
        ];
        if let Some((name, v)) = derived.iter().find(|(_, v)| *v > U32) {
            return fail(format!("{what} {name} = {v}"));
        }
        if it * ot * 48 > u64::MAX as u128 || m * ys + yo + n > u64::MAX as u128 {
            return fail(format!("{what} trellis / output extent"));
        }
    }
    if kmax > U32 || m * kmax > U32 {
        return fail(format!("M * max dense K ({m} * {kmax})"));
    }
    let rows = crate::wave2::stq_xp_rows(m_cap, false) as u128;
    if 2 * rows * kmax > usize::MAX as u128 {
        return fail(format!("`stq_xp` bytes 2 * {rows} * {kmax}"));
    }
    Ok(())
}

/// [`w6d_k6_bounds`] at the rows `Scr` allocates (`w6_moe_alloc_rows(alloc_m, Q38_BMAX)`), only with `K6_SMAT=1`.
pub fn w6d_open_bounds(
    cfg: &ModelCfg,
    w2: &Wave2Cfg,
    w6: &Wave6aCfg,
    chunk_m: usize,
    bmax: usize,
) -> Result<(), String> {
    if !w6.w6d.k6_smat {
        return Ok(());
    }
    let alloc_m = crate::wave2::alloc_rows(chunk_m, w2.tail_merge_max);
    w6d_k6_bounds(cfg, crate::wave2::w6_moe_alloc_rows(alloc_m, bmax))
}

/// `stq_xp` bytes for `rows` FP16 rows of the widest dense input (`d` / `mix_out_max` / `sh_inter`); panics on
/// overflow (open already rejected it with `Config` under `K6_SMAT=1`).
pub fn stq_xp_bytes(cfg: &ModelCfg, rows: usize) -> usize {
    let kmax = w6d_dense_projs_u128(cfg)
        .ok()
        .and_then(|(_, k)| usize::try_from(k).ok())
        .unwrap_or_else(|| panic!("stq_xp: dense K overflows usize"));
    rows.checked_mul(kmax)
        .and_then(|n| n.checked_mul(2))
        .unwrap_or_else(|| panic!("stq_xp: {rows} rows x {kmax} FP16 overflows usize"))
}

/// Checked host ABI of one `k_stq_h128_pre_pf` + `k_stq_k6_smat_w6d` dispatch: `pre` = `(K, M, x_stride, ksliced)`,
/// `dims` = `(IT, OT, M, y_stride)`, `opts` = `(y_col_off, 1, 0, 0)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct W6dK6Abi {
    pub pre: [u32; 4],
    pub dims: [u32; 4],
    pub opts: [u32; 4],
}

/// Astra R1 B1/M1: `Err` when `stq_xp` (`xp_len` B) cannot hold `mt x k` FP16, a 32-bit kernel index would wrap, or any
/// ABI scalar would be truncated by `u32` (never a silent `as u32`).
pub fn w6d_k6_abi(
    (k, n, mt): (usize, usize, usize),
    (x_stride, x_ksliced): (usize, bool),
    (y_stride, y_col_off): (usize, usize),
    xp_len: u64,
) -> Result<W6dK6Abi, String> {
    let u = |what: &str, v: Option<usize>| {
        v.and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| format!("w6d_k6_smat: {what} exceeds u32::MAX (K={k}, N={n}, M={mt})"))
    };
    let need = mt.checked_mul(k).and_then(|e| e.checked_mul(2));
    if !need.is_some_and(|b| b as u64 <= xp_len) {
        return Err(format!(
            "w6d_k6_smat: stq_xp capacity {xp_len} B < {mt} x {k} FP16"
        ));
    }
    u("M * K", mt.checked_mul(k))?;
    u("M * x_stride", mt.checked_mul(x_stride))?;
    u("OT * 48", (n / 16).checked_mul(48))?;
    u("y_col_off + N", y_col_off.checked_add(n))?;
    let y_end = mt
        .checked_mul(y_stride)
        .and_then(|v| v.checked_add(y_col_off)?.checked_add(n));
    if y_end.is_none() {
        return Err(format!(
            "w6d_k6_smat: output extent overflows (M={mt}, y_stride={y_stride})"
        ));
    }
    let (m32, ks) = (u("M", Some(mt))?, x_ksliced as u32);
    Ok(W6dK6Abi {
        pre: [u("K", Some(k))?, m32, u("x_stride", Some(x_stride))?, ks],
        dims: [
            u("IT", Some(k / 16))?,
            u("OT", Some(n / 16))?,
            m32,
            u("y_stride", Some(y_stride))?,
        ],
        opts: [u("y_col_off", Some(y_col_off))?, 1, 0, 0],
    })
}

/// Checked host ABI of the Wave 6A / 6D whole-chunk MoE planner, pre-rotation, and MMA dispatches:
/// `plan_cfg = (M_act, ne, slot_cap, tile_rows)`, `w6c = (xh_rows, slot_cap, tile_rows, 0)`, and MMA TG threads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct W6MoeAbi {
    pub plan_cfg: [u32; 4],
    pub w6c: [u32; 4],
    pub mma_threads: u64,
}

/// Checked ABI builder for `Enc::w6_moe_routed`: rejects `mt == 0`, `mt > W6_MAX_M`, `ne` out of `1..=W6_MAX_NE`,
/// insufficient `xh_rows` padding, or any `u32` truncation (zero silent `as u32`).
pub fn w6_moe_abi(
    mt: usize,
    ne: usize,
    slot_cap: usize,
    xh_rows: usize,
    moe_smat: bool,
) -> Result<W6MoeAbi, String> {
    use super::msl_prefill_wave6::{W6_MAX_M, W6_MAX_NE, W6_XH_PAD_ROWS};
    use super::msl_wave6d_smat::{w6d_moe_dispatch_threads, w6d_moe_tile_rows};
    if !(1..=W6_MAX_M).contains(&mt) {
        return Err(format!("w6_moe_abi: mt={mt} out of range 1..={W6_MAX_M}"));
    }
    if !(1..=W6_MAX_NE).contains(&ne) {
        return Err(format!("w6_moe_abi: ne={ne} out of range 1..={W6_MAX_NE}"));
    }
    let min_xh = slot_cap
        .checked_add(W6_XH_PAD_ROWS)
        .ok_or_else(|| format!("w6_moe_abi: slot_cap={slot_cap} + pad overflows usize"))?;
    if slot_cap == 0 || xh_rows < min_xh {
        return Err(format!(
            "w6_moe_abi: xh_rows={xh_rows} < slot_cap={slot_cap} + {W6_XH_PAD_ROWS}"
        ));
    }
    let tile_rows = w6d_moe_tile_rows(moe_smat);
    let u = |what: &str, v: usize| {
        u32::try_from(v).map_err(|_| format!("w6_moe_abi: {what}={v} exceeds u32::MAX"))
    };
    let (m32, ne32, sc32, xh32, tr32) = (
        u("mt", mt)?,
        u("ne", ne)?,
        u("slot_cap", slot_cap)?,
        u("xh_rows", xh_rows)?,
        u("tile_rows", tile_rows)?,
    );
    Ok(W6MoeAbi {
        plan_cfg: [m32, ne32, sc32, tr32],
        w6c: [xh32, sc32, tr32, 0],
        mma_threads: w6d_moe_dispatch_threads(moe_smat),
    })
}
