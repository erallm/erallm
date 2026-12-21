//! ADR-0003 Metal Wave 3: opt-in QSA attention toggles, the split-count planner, and scratch sizing (0-GPU testable).
//!
//! Both toggles default OFF (ADR-0003 Gate 5). With both unset no Wave 3 library is compiled, no Wave 3 buffer is
//! allocated (`w3_buf_plan` is empty), and every baseline dispatch runs unchanged.
//! - `ERALLM_METAL_QSA_DECODE_SPLIT` (`0`): single-stream decode / verify attention as `k_qsa_kvput` +
//!   `k_attn_step_qsa_gsk` (grid `(NQ / G, S_max, M)`, `G = attn_pf_qsa_g_for(nq, nkv)`, per-token
//!   `S = choose_qsa_decode_splits(cap, nk)`, never a function of `M`) + `k_qsa_gsk_comb` (grid `(NQ, M)`).
//! - `ERALLM_METAL_QSA_PF_UNION` (`0`): sparse prefill rows in 4-query tiles: `k_qsa_pf_tile_union` builds the sorted
//!   unique pool list + per-pool query bitmask, then `k_attn_pf_qsa_union` reads each union KV block once per tile.

use crate::wave2::{env_value, parse_flag};

pub const ENV_QSA_DECODE_SPLIT: &str = "ERALLM_METAL_QSA_DECODE_SPLIT";
pub const ENV_QSA_PF_UNION: &str = "ERALLM_METAL_QSA_PF_UNION";

/// Largest split count `S` of `k_attn_step_qsa_gsk` (partial rows per `(token, head)` in `W3Buf::Split`).
pub const W3_MAX_SPLITS: usize = 32;
/// Threadgroup target of the planner (`>= 1.6x` the 40 GPU cores of an M4 Max).
pub const W3_TARGET_TGS: usize = 64;
/// Wave 6L-2 (`ERALLM_METAL_WAVE6_DECODE=1`) largest split count of `k_attn_step_qsa_gsk_w6h` (scratch bound).
pub const W6H_QSA_MAX_SPLITS: usize = 64;
/// Wave 6L-2 split cap of `k_attn_step_qsa_gsk_w6h` on both models. M4 Max in-process sweep (35B / 125B, `M = 1, 3,
/// 6`, pos 1024 / 4096, topk 512): cap 32 beat 16 and tied 64 within run-to-run noise, and halves the comb's
/// partials vs 64.
pub const W6H_QSA_SPLIT_CAP: usize = 32;

/// Split cap `W6SC` of a `k_attn_step_qsa_gsk_w6h` shape: `cap = 0` is [`W6H_QSA_SPLIT_CAP`], otherwise `cap`
/// (`<= W6H_QSA_MAX_SPLITS`). A build constant, so per-token `S = choose_qsa_decode_splits(cap, nk)` stays a
/// function of `(cap, nk)` only, never of `M`.
pub fn w6h_qsa_split_cap(cap: usize) -> usize {
    assert!(
        cap <= W6H_QSA_MAX_SPLITS,
        "w6h QSA split cap {cap} > {W6H_QSA_MAX_SPLITS}"
    );
    if cap == 0 {
        W6H_QSA_SPLIT_CAP
    } else {
        cap
    }
}

/// Float offset of the pre-scaled q rows `[mmax][nq][hd]` inside the Wave 6L-2 split scratch (after the partials).
pub fn w6h_qsa_q_offset(nq: usize, hd: usize, mmax: usize, cap: usize) -> usize {
    mmax * nq * cap * (hd + 2)
}

/// `bt = (0, M, tt0, live_floor)` of the four Wave 6L-2 QSA decode stages (`k_qsa_kvput`, `k_qsa_qprep_w6h`,
/// `k_attn_step_qsa_gsk_w6h`, `k_qsa_gsk_comb_w6h`), which skip token `t` iff `t >= bt.w && t >= active` with
/// `active = ctl[3] == 0 ? MMAX : min(ctl[3], MMAX)`. Masked steps pass `bt.w = 0`, so all four stages honor `ctl[3]`
/// strictly (no KV row or output of an inactive token is written, even when `ctl[3] < mask_lo()`), matching the
/// `w6h_live` projections; unmasked steps pass `64` (every token of the step runs).
pub fn w6h_qsa_bt(m: usize, tt0: u32, masked: bool) -> [u32; 4] {
    [0, m as u32, tt0, if masked { 0 } else { 64 }]
}

/// Bytes of the Wave 6L-2 split scratch: partials `[mmax][nq][W6H_QSA_MAX_SPLITS][hd + 2]` + q rows `[mmax][nq][hd]`.
pub fn w6h_qsa_split_bytes(nq: usize, hd: usize, mmax: usize) -> usize {
    4 * (w6h_qsa_q_offset(nq, hd, mmax, W6H_QSA_MAX_SPLITS) + mmax * nq * hd)
}
/// Minimum keys per split (2 keys per simdgroup of the 8-simdgroup threadgroup).
pub const W3_MIN_KEYS_PER_SPLIT: usize = 16;
/// Sparse queries per `k_qsa_pf_tile_union` / `k_attn_pf_qsa_union` tile (one simdgroup per query).
pub const W3_PF_TILE_Q: usize = 4;
/// Largest union list per tile (`4 * IXTOPK` pool ids); the bitonic sort length is its next power of two.
pub const W3_UNION_CAP: usize = 2048;

/// Validated per-open Wave 3 toggles (stored on `Scr::w3cfg`; never cached process-wide).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Wave3QsaCfg {
    pub decode_split: bool,
    pub pf_union: bool,
    /// Wave 6L-2 W6H QSA decode (`k_qsa_qprep_w6h` + `k_attn_step_qsa_gsk_w6h` + `k_qsa_gsk_comb_w6h` and the
    /// [`w6h_qsa_split_bytes`] split scratch): set only by [`Wave3QsaCfg::with_w6h`] from the open's validated
    /// `Wave6hCfg::decode` (never env-read), and only together with `decode_split`.
    pub w6h: bool,
}

/// Both Wave 3 toggles unset (the baseline).
pub const WAVE3_OFF: Wave3QsaCfg = Wave3QsaCfg {
    decode_split: false,
    pf_union: false,
    w6h: false,
};

impl Wave3QsaCfg {
    /// This open's toggles with the W6H QSA decode path enabled iff `decode` (`ERALLM_METAL_WAVE6_DECODE=1`, from
    /// `Wave6hCfg`) and `decode_split`.
    pub const fn with_w6h(self, decode: bool) -> Self {
        Self {
            w6h: decode && self.decode_split,
            ..self
        }
    }

    /// [`Self::with_w6h`] plus the W6H QSA shape gate ([`super::wave3_msl::w6h_qsa_validate`]) applied only when the
    /// W6H QSA kernels are used (`w6h`). `load_model_under_lock` runs it before library assembly / `Kern::bind_wave3`,
    /// so an unsupported GQA group is a clean config error, never the `w6h_gsk_shape` assert; `DECODE=1` without
    /// `DECODE_SPLIT=1` leaves `w6h` off and does not check the QSA shape.
    pub fn w6h_open(self, decode: bool, cfg: &crate::model_cfg::ModelCfg) -> Result<Self, String> {
        let w3 = self.with_w6h(decode);
        if w3.w6h {
            super::wave3_msl::w6h_qsa_validate(cfg).map_err(|e| {
                format!("ERALLM_METAL_WAVE6_DECODE=1 + {ENV_QSA_DECODE_SPLIT}=1: {e}")
            })?;
        }
        Ok(w3)
    }

    /// Build from a `std::env::var`-shaped lookup: unset / empty / `0` = off, `1` = on, anything else (including
    /// non-UTF-8 values) is an error.
    pub fn from_var_lookup(
        get: impl Fn(&str) -> Result<String, std::env::VarError>,
    ) -> Result<Self, String> {
        let val = |k: &str| env_value(k, get(k));
        Ok(Self {
            decode_split: parse_flag(ENV_QSA_DECODE_SPLIT, val(ENV_QSA_DECODE_SPLIT)?.as_deref())?,
            pf_union: parse_flag(ENV_QSA_PF_UNION, val(ENV_QSA_PF_UNION)?.as_deref())?,
            w6h: false,
        })
    }

    /// Build from an `Option` lookup (pure; unit tests inject a map instead of touching the process env).
    pub fn from_lookup(get: impl Fn(&str) -> Option<String>) -> Result<Self, String> {
        Self::from_var_lookup(|k| get(k).ok_or(std::env::VarError::NotPresent))
    }

    /// Whether any Wave 3 toggle is set.
    pub fn any(&self) -> bool {
        *self != WAVE3_OFF
    }
}

/// Per-open resolution for the Metal loader: parse + validate the toggles, reject a union toggle the session's
/// QSA budget cannot hold (`4 * topk <= W3_UNION_CAP`), validate `Q38_QSA_G` / `Q38_KPROF_QSAG` (including GQA
/// divisibility when `qsa_heads = Some((nq, nkv))`, R6-M1), and verify `k_qsa_kvput` will exist when
/// `DECODE_SPLIT=1` (before any lock or `TOPK`/`QG` cache initialization, R5-M1).
pub fn open_cfg(
    get: impl Fn(&str) -> Result<String, std::env::VarError>,
    topk: usize,
    qsa_heads: Option<(usize, usize)>,
) -> Result<Wave3QsaCfg, String> {
    let w3 = Wave3QsaCfg::from_var_lookup(&get)?;
    if w3.pf_union && !(1..=W3_UNION_CAP / 4).contains(&topk) {
        return Err(format!(
            "{ENV_QSA_PF_UNION}=1 needs 1 <= Q38_QSA_TOPK <= {} (got {topk})",
            W3_UNION_CAP / 4
        ));
    }
    let kvput_avail = super::try_qsa_kvput_available(&get, super::cached_qsa_g(), qsa_heads)?;
    if w3.decode_split && !kvput_avail {
        return Err(format!(
            "{ENV_QSA_DECODE_SPLIT}=1 reuses k_qsa_kvput: set Q38_QSA_G != 0 (and non-zero Q38_KPROF_QSAG if set)"
        ));
    }
    Ok(w3)
}

/// This open's Wave 3 config for model `cfg`: [`open_cfg`] with `cfg`'s QSA heads, then
/// [`Wave3QsaCfg::w6h_open`] (`decode` = the validated `ERALLM_METAL_WAVE6_DECODE`), all before library assembly.
pub fn open_w6h(
    get: impl Fn(&str) -> Result<String, std::env::VarError>,
    topk: usize,
    cfg: &crate::model_cfg::ModelCfg,
    decode: bool,
) -> Result<Wave3QsaCfg, String> {
    open_cfg(get, topk, Some((cfg.qsa_qh, cfg.qsa_kvh)))?.w6h_open(decode, cfg)
}

/// Tri-state Wave 3 + W6H QSA open: `Off` keeps `w6h=false`; `On` fails closed if `w6h_qsa_validate(cfg)` fails;
/// `Auto` demotes `decode` to `Tri::Off` (with `w3.w6h=false`) if `w6h_qsa_validate(cfg)` fails, while genuine
/// Wave 3 env errors from [`open_cfg`] always propagate.
pub fn open_w6h_tri(
    get: impl Fn(&str) -> Result<String, std::env::VarError>,
    topk: usize,
    cfg: &crate::model_cfg::ModelCfg,
    decode: crate::backend::spec_runtime::Tri,
) -> Result<(Wave3QsaCfg, crate::backend::spec_runtime::Tri), String> {
    use crate::backend::spec_runtime::Tri;
    let base = open_cfg(get, topk, Some((cfg.qsa_qh, cfg.qsa_kvh)))?;
    match decode {
        Tri::Off => Ok((base, Tri::Off)),
        Tri::On => Ok((base.w6h_open(true, cfg)?, Tri::On)),
        Tri::Auto => match base.w6h_open(true, cfg) {
            Ok(w3) => Ok((w3, Tri::Auto)),
            Err(_) => Ok((base, Tri::Off)),
        },
    }
}

/// Bind Wave 3 QSA kernels with `Tri::Auto` W6H fallback: if `decode == Tri::Auto && w3.w6h` and
/// `try_bind(w3)` fails (e.g., W6H QSA compile or PSO failure), clears `w3.w6h` and retries baseline
/// Wave 3 QSA once. Explicit `Tri::On` fails closed without retrying.
pub(crate) fn bind_wave3_with_auto_fallback<F>(
    w3: &mut Wave3QsaCfg,
    decode: crate::backend::spec_runtime::Tri,
    mut try_bind: F,
) -> Result<(), String>
where
    F: FnMut(&Wave3QsaCfg) -> Result<(), String>,
{
    match try_bind(w3) {
        Ok(()) => Ok(()),
        Err(e) if decode == crate::backend::spec_runtime::Tri::Auto && w3.w6h => {
            eprintln!("ERALLM_METAL_WAVE6_DECODE auto QSA fallback: {e}");
            w3.w6h = false;
            try_bind(w3)
        }
        Err(e) => Err(e),
    }
}

/// Keys attended by position `pos` (`k_attn_step_qsa*` / `k_attn_pf_qsa_g`): sparse (`(pos + 1) / 4 > topk`) =
/// `4 topk` selected keys + the tail `[4 ((pos + 1) / 4), pos]`; dense = every key `<= pos`.
pub fn qsa_nk(pos: usize, topk: usize) -> usize {
    let qc = (pos + 1) / 4;
    if qc > topk {
        4 * topk + (pos + 1 - 4 * qc)
    } else {
        pos + 1
    }
}

/// Split cap of `k_attn_step_qsa_gsk` for `nq` heads in groups of `g` (a per-model constant, never a function of the
/// verify width): `min(max_splits, ceil(W3_TARGET_TGS / (nq / g)))`, at least 1. E.g. 35B (`nq = 16`, `g = 8`): 32;
/// qwen3.8 (`nq = 24`, `g = 6`): 16.
pub fn qsa_decode_split_cap(nq: usize, g: usize, max_splits: usize) -> usize {
    let base = (nq / g.max(1)).max(1);
    W3_TARGET_TGS.div_ceil(base).min(max_splits).max(1)
}

/// Split count `S(nk) = clamp(nk / W3_MIN_KEYS_PER_SPLIT, 1, cap)` of one token over its own `nk` keys (R1-B1).
/// `S` and the key partition depend only on `(cap, nk)`, so a token at position `pos` runs the same splits and the
/// same FP32 reduction tree whether it is decoded alone (`M = 1`) or verified with `M = 2..6` drafts. The kernels
/// compute it per token from `pos`; the host only sizes the grid with it.
pub fn choose_qsa_decode_splits(cap: usize, nk: usize) -> usize {
    (nk / W3_MIN_KEYS_PER_SPLIT).min(cap).max(1)
}

/// Grid `y` of `k_attn_step_qsa_gsk` for a step whose tokens sit at `positions`: the largest per-token `S`
/// (threadgroups with `sp >= S(token)` exit at once and are never merged).
pub fn qsa_decode_grid_splits(
    cap: usize,
    topk: usize,
    positions: impl IntoIterator<Item = usize>,
) -> usize {
    positions
        .into_iter()
        .map(|p| choose_qsa_decode_splits(cap, qsa_nk(p, topk)))
        .max()
        .unwrap_or(1)
}

/// Sparse rows `[t_first, t_first + n_sparse)` of a prefill sub-batch in `W3_PF_TILE_Q`-query tiles.
pub fn pf_union_tiles(n_sparse: usize) -> usize {
    n_sparse.div_ceil(W3_PF_TILE_Q)
}

/// Checked bitonic sort length of `k_qsa_pf_tile_union`: the next power of two of `4 * topk`, returning
/// `None` if `4 * topk` or its power-of-two rounding overflows `usize` or `u32` (R2-M1).
pub fn checked_union_sort_len(topk: usize) -> Option<usize> {
    let n = W3_PF_TILE_Q
        .checked_mul(topk)?
        .checked_next_power_of_two()?;
    u32::try_from(n).ok()?;
    Some(n)
}

/// Bitonic sort length of `k_qsa_pf_tile_union`: the next power of two of `4 * topk`.
pub fn union_sort_len(topk: usize) -> usize {
    checked_union_sort_len(topk)
        .unwrap_or_else(|| panic!("union_sort_len: 4 * {topk} overflows u32 bitonic sort length"))
}

/// Production eligibility predicate shared by `w3_decode_sparse_on` and the width-parity tests (R2-B1 + R3-m1).
pub fn decode_sparse_eligible(
    decode_split: bool,
    has_ix: bool,
    single_stream: bool,
    m: usize,
    mmax: usize,
) -> bool {
    decode_split && has_ix && single_stream && (1..=mmax).contains(&m)
}

/// Production eligibility predicate shared by `w3_decode_dense_on` and the width-parity tests (R2-B1 + R3-m1).
pub fn decode_dense_eligible(
    decode_split: bool,
    has_ix: bool,
    single_stream: bool,
    pos: usize,
    m: usize,
    mmax: usize,
    topk: usize,
) -> bool {
    decode_sparse_eligible(decode_split, has_ix, single_stream, m, mmax) && (pos + m) / 4 <= topk
}

/// Pure single-stream decode routing helper mirroring `step_x_attn` + `w3_decode_{dense,sparse}_on` via the shared
/// production predicates above. Width-independent for every `(has_ix, pos)` (R2-B1 + R3-m1).
pub fn decode_uses_wave3(
    decode_split: bool,
    has_ix: bool,
    pos: usize,
    m: usize,
    mmax: usize,
    topk: usize,
) -> bool {
    let any_sparse = has_ix && (0..m).any(|t| (pos + t + 1) / 4 > topk);
    if any_sparse {
        decode_sparse_eligible(decode_split, has_ix, true, m, mmax)
    } else {
        decode_dense_eligible(decode_split, has_ix, true, pos, m, mmax, topk)
    }
}

/// Opt-in Wave 3 buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum W3Buf {
    /// `k_attn_step_qsa_gsk` partials `[MMAX][NQ][cap][HD + 2]` f32 (`MX`, `Z`, `O[HD]`), allocated for
    /// `cap = W3_MAX_SPLITS`.
    Split,
    /// Union pool ids `[tiles][4 topk]` u32.
    UPools,
    /// Union query bitmask `[tiles][4 topk]` u8 (bit `q`: query `t0 + q` selected the pool).
    UMask,
    /// Union length per tile `[tiles]` u32.
    UCnt,
}

/// Byte sizes of the Wave 3 buffers for `nq` heads of width `hd`, QSA budget `topk`, `mmax` decode tokens and
/// `pf_sub` prefill rows per QSA sub-batch (`Split` grows to [`w6h_qsa_split_bytes`] when `w3.w6h`). Empty when
/// both toggles are off.
pub fn w3_buf_plan(
    w3: &Wave3QsaCfg,
    nq: usize,
    hd: usize,
    topk: usize,
    mmax: usize,
    pf_sub: usize,
) -> Vec<(W3Buf, usize)> {
    let mut v = Vec::new();
    if w3.decode_split {
        let base = 4 * mmax * nq * W3_MAX_SPLITS * (hd + 2);
        // Wave 6L-2: the W6H partials (cap `W6H_QSA_MAX_SPLITS`) + pre-scaled q rows share the split scratch.
        let w6h = if w3.w6h {
            w6h_qsa_split_bytes(nq, hd, mmax)
        } else {
            0
        };
        v.push((W3Buf::Split, base.max(w6h)));
    }
    if w3.pf_union {
        let (tiles, cap) = (pf_union_tiles(pf_sub), W3_PF_TILE_Q * topk);
        v.push((W3Buf::UPools, 4 * tiles * cap));
        v.push((W3Buf::UMask, tiles * cap));
        v.push((W3Buf::UCnt, 4 * tiles));
    }
    v
}

/// Total Wave 3 scratch bytes (`0` with both toggles off).
pub fn w3_scratch_bytes(
    w3: &Wave3QsaCfg,
    nq: usize,
    hd: usize,
    topk: usize,
    mmax: usize,
    pf_sub: usize,
) -> u64 {
    w3_buf_plan(w3, nq, hd, topk, mmax, pf_sub)
        .iter()
        .map(|&(_, b)| b as u64)
        .sum()
}

#[cfg(test)]
#[path = "wave3_tests.rs"]
mod tests;
