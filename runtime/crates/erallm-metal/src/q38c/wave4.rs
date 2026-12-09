//! ADR-0003 Metal Wave 4: opt-in toggles, MTP draft-chain slot / position arithmetic, and the standalone
//! `wave4_mtp.metal` library (0-GPU testable). All three toggles stay opt-in until a quiet M4 Max ABBA qualifies them
//! (ADR-0003 Gate 5):
//! - `ERALLM_METAL_K6_M6` (`0`): dense STQ K6 projections at `M = 4..=6` run the fused-H128 K-split GEMV / Split-K
//!   kernels `k_stq_k6_{gemv,sk}_m{4,5,6}` (separate `wave4_k6_m6.metal` library) instead of `k_stq_h128_pre` + MMA.
//! - `ERALLM_METAL_MTP_MAX_DRAFTS` (unset = `2`): MTP drafts per step `1..=5` (`d1..d5`, verify widths up to 6).
//! - `ERALLM_METAL_MTP_ADAPT` (`0`): windowed adaptive draft depth in `1..=mtp_max_drafts` (starts at `min(2, max)`,
//!   demotes on low windowed MTP acceptance `< 0.48`, promotes on sustained `> 0.72`).
//!
//! Parsed fresh per model open (no `OnceLock`); the validated [`Wave4Cfg`] lives on `Scr::w4cfg`.

use crate::wave2::env_value;

pub const ENV_K6_M6: &str = "ERALLM_METAL_K6_M6";
pub const ENV_MTP_MAX_DRAFTS: &str = "ERALLM_METAL_MTP_MAX_DRAFTS";
pub const ENV_MTP_ADAPT: &str = "ERALLM_METAL_MTP_ADAPT";
/// Baseline MTP drafts per step (`d1`, `d2`).
pub const MTP_DRAFTS_DEFAULT: usize = 2;
/// Largest accepted `ERALLM_METAL_MTP_MAX_DRAFTS` (anchor + 5 drafts = `MMAX = 6`).
pub const MTP_DRAFTS_MAX: usize = 5;
/// Rolling window size (rounds) for [`AdaptiveDraftDepth`].
pub const ADAPT_WINDOW: usize = 16;
/// Minimum rounds at the current depth before demoting.
pub const ADAPT_MIN_DEMOTE_ROUNDS: usize = 3;
/// Minimum rounds at the current depth before promoting.
pub const ADAPT_MIN_PROMOTE_ROUNDS: usize = 6;
/// Cooldown rounds after a demotion during which promotions are blocked.
pub const ADAPT_PROMOTE_COOLDOWN: usize = 6;
/// Windowed per-draft acceptance rate below which depth demotes (`< 0.48`).
pub const ADAPT_DEMOTE_BELOW: f32 = 0.48;
/// Windowed per-draft acceptance rate above which depth promotes (`> 0.72`).
pub const ADAPT_PROMOTE_ABOVE: f32 = 0.72;

/// `bufs.sp` slot of the fused-path `d1` (`k_acceptx` reads `sp[MMAX]`); `d_k` at `SP_FUSED_D1 + k - 1`.
pub const SP_FUSED_D1: usize = crate::eng::MMAX;
/// `bufs.sp` slots `[SP_EMITTED, SP_EMITTED + A)`: emitted tokens fed to `run_cb_mtp_refresh` (`A <= MMAX`).
pub const SP_EMITTED: usize = 6;
/// `bufs.sp` slot of the `ensure_mtp_seeded` anchor token.
pub const SP_SEED_ANCHOR: usize = 11;
/// `bufs.sp` slot of the host-path (`ensure_mtp_seeded` / `run_cb_mtp_refresh`) `d1`; `d_k` at `SP_HOST_D1 + k - 1`.
pub const SP_HOST_D1: usize = 12;
/// Baseline `bufs.sp` slots (64 B) and `bufs.phat` slots (16 B).
pub const SP_BASE_SLOTS: usize = 16;
pub const PHAT_BASE_SLOTS: usize = 4;
/// Reserved control blocks at the tail of `ctl` (`[nslot - CHAIN_CTL_TAIL, nslot)`, all `> tmax`), never a step's
/// block: `d_k` (`k >= 3`) runs the MTP layer on block `nslot - CHAIN_CTL_TAIL + (k - 3)`.
pub const CHAIN_CTL_TAIL: usize = 8;

/// Validated per-open Wave 4 toggles (stored on `Scr::w4cfg`; never cached process-wide).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Wave4Cfg {
    pub k6_m6: bool,
    pub mtp_max_drafts: usize,
    pub mtp_adapt: bool,
}

/// All toggles unset (the baseline: M = 4..6 K6 via MMA, fixed 2 MTP drafts, adaptive depth off).
pub const WAVE4_OFF: Wave4Cfg = Wave4Cfg {
    k6_m6: false,
    mtp_max_drafts: MTP_DRAFTS_DEFAULT,
    mtp_adapt: false,
};

impl Default for Wave4Cfg {
    fn default() -> Self {
        WAVE4_OFF
    }
}

/// Parse `ERALLM_METAL_MTP_MAX_DRAFTS`: unset / empty (after trimming, as every Wave 2/3 toggle) = `2`; exactly one
/// of `1`..`5` is accepted; anything else (`0`, `6`, `+3`, `03`, non-integers) is an error.
pub fn parse_mtp_max_drafts(raw: Option<&str>) -> Result<usize, String> {
    let Some(v) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(MTP_DRAFTS_DEFAULT);
    };
    match v {
        "1" | "2" | "3" | "4" | "5" => Ok(v.parse().expect("single digit")),
        _ => Err(format!(
            "{ENV_MTP_MAX_DRAFTS}={v:?} must be an integer in 1..={MTP_DRAFTS_MAX}"
        )),
    }
}

impl Wave4Cfg {
    /// Build from a `std::env::var`-shaped lookup (non-UTF-8 values are errors, not "unset").
    pub fn from_var_lookup(
        get: impl Fn(&str) -> Result<String, std::env::VarError>,
    ) -> Result<Self, String> {
        let val = |k: &str| env_value(k, get(k));
        Ok(Self {
            k6_m6: crate::wave2::parse_flag(ENV_K6_M6, val(ENV_K6_M6)?.as_deref())?,
            mtp_max_drafts: parse_mtp_max_drafts(val(ENV_MTP_MAX_DRAFTS)?.as_deref())?,
            mtp_adapt: crate::wave2::parse_flag(ENV_MTP_ADAPT, val(ENV_MTP_ADAPT)?.as_deref())?,
        })
    }

    /// Build from an `Option` lookup (pure; unit tests inject a map instead of touching the process env).
    pub fn from_lookup(get: impl Fn(&str) -> Option<String>) -> Result<Self, String> {
        Self::from_var_lookup(|k| get(k).ok_or(std::env::VarError::NotPresent))
    }

    /// Whether any Wave 4 toggle differs from the baseline.
    pub fn any(&self) -> bool {
        *self != WAVE4_OFF
    }

    /// Whether drafts `d3..` exist (needs the `wave4_mtp.metal` library; `sp` / `phat` stay at baseline sizes
    /// through depth 4 and grow only at depth 5).
    pub fn mtp_chain(&self) -> bool {
        self.mtp_max_drafts > MTP_DRAFTS_DEFAULT
    }
}

/// Pure, 0-GPU testable windowed adaptive MTP draft-depth tracker (`ERALLM_METAL_MTP_ADAPT=1`).
/// When disabled (`false`, default), `active_max()` is a pass-through returning `max_drafts`.
/// When enabled, starts at `min(2, max_drafts)`, demotes `-1` on `< 0.48` windowed per-draft MTP
/// acceptance (after `>= 3` rounds, arming a 6-round promote cooldown), and promotes `+1` up to
/// `max_drafts` on `> 0.72` acceptance (after `>= 6` rounds with cooldown expired).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdaptiveDraftDepth {
    enabled: bool,
    max_drafts: usize,
    cur: usize,
    drafted: [u8; ADAPT_WINDOW],
    accepted: [u8; ADAPT_WINDOW],
    slot: usize,
    len: usize,
    promote_cooldown: usize,
    skip_next_obs: bool,
}

impl AdaptiveDraftDepth {
    pub fn new(enabled: bool, max_drafts: usize) -> Self {
        let max_d = max_drafts.clamp(1, MTP_DRAFTS_MAX);
        let cur = if enabled {
            max_d.min(MTP_DRAFTS_DEFAULT)
        } else {
            max_d
        };
        Self {
            enabled,
            max_drafts: max_d,
            cur,
            drafted: [0; ADAPT_WINDOW],
            accepted: [0; ADAPT_WINDOW],
            slot: 0,
            len: 0,
            promote_cooldown: 0,
            skip_next_obs: false,
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub fn active_max(&self) -> usize {
        self.cur
    }

    /// Clear any pending stale-depth skip (called when drafts are cleared or freshly seeded at `self.cur`).
    pub fn clear_skip_next_obs(&mut self) {
        self.skip_next_obs = false;
    }

    /// Record one verify round's `(drafted, accepted_drafts)`. Returns `true` iff `self.cur` changed;
    /// when `has_stale_next_drafts` is true on a depth switch (the transition round already drafted its
    /// next-step cache at the previous depth), arms `skip_next_obs` so the next round is not charged to
    /// the new depth's window.
    pub fn observe(
        &mut self,
        drafted: usize,
        accepted_drafts: usize,
        has_stale_next_drafts: bool,
    ) -> bool {
        if !self.enabled || self.max_drafts <= 1 || drafted == 0 {
            return false;
        }
        if self.skip_next_obs {
            self.skip_next_obs = false;
            return false;
        }
        let d = drafted.min(u8::MAX as usize);
        let a = accepted_drafts.min(d);
        self.drafted[self.slot] = d as u8;
        self.accepted[self.slot] = a as u8;
        self.slot = (self.slot + 1) % ADAPT_WINDOW;
        self.len = (self.len + 1).min(ADAPT_WINDOW);
        self.promote_cooldown = self.promote_cooldown.saturating_sub(1);
        if self.len < ADAPT_MIN_DEMOTE_ROUNDS {
            return false;
        }
        let d_sum: usize = self.drafted[..self.len].iter().map(|&v| v as usize).sum();
        let a_sum: usize = self.accepted[..self.len].iter().map(|&v| v as usize).sum();
        if d_sum == 0 {
            return false;
        }
        let rate = a_sum as f32 / d_sum as f32;
        if self.cur > 1 && rate < ADAPT_DEMOTE_BELOW {
            self.cur -= 1;
            self.promote_cooldown = ADAPT_PROMOTE_COOLDOWN;
            self.slot = 0;
            self.len = 0;
            self.skip_next_obs = has_stale_next_drafts;
            true
        } else if self.cur < self.max_drafts
            && self.len >= ADAPT_MIN_PROMOTE_ROUNDS
            && self.promote_cooldown == 0
            && rate > ADAPT_PROMOTE_ABOVE
        {
            self.cur += 1;
            self.slot = 0;
            self.len = 0;
            self.skip_next_obs = has_stale_next_drafts;
            true
        } else {
            false
        }
    }
}

/// Per-open resolution: parse + validate once in preflight before `METAL_OPEN_LOCK` and pass into `load_model_under_lock`.
pub fn open_cfg(
    get: impl Fn(&str) -> Result<String, std::env::VarError>,
) -> Result<Wave4Cfg, String> {
    Wave4Cfg::from_var_lookup(get)
}

fn round4(n: usize) -> usize {
    n.div_ceil(4) * 4
}

/// `bufs.sp` bytes for `max_drafts`: 64 B (baseline) while `SP_HOST_D1 + max_drafts <= 16` (`max_drafts <= 4`),
/// 80 B for `max_drafts = 5` (host drafts `sp[12..17)`).
pub fn sp_bytes(max_drafts: usize) -> u64 {
    (4 * round4(SP_BASE_SLOTS.max(SP_HOST_D1 + max_drafts))) as u64
}

/// `bufs.phat` bytes for `max_drafts` (`p_k` at f32 slot `k - 1`): 16 B (baseline) for `max_drafts <= 4`, 32 B for 5.
pub fn phat_bytes(max_drafts: usize) -> u64 {
    (4 * round4(PHAT_BASE_SLOTS.max(max_drafts))) as u64
}

/// Drafts to encode for one MTP chain. `d1` needs no new MTP KV row; `d_k` (`k >= 2`) writes MTP KV row
/// `row2 + k - 2`, so `n` is clamped to keep every row `< tmax` (`k <= tmax + 1 - row2`). `row2` is the row of `d2`
/// (exact host position, or the fused path's upper bound `pos + w`). `chain = false` (caller wants `d1` only) or
/// `max_drafts = 1` gives `1`. Baseline parity: `max_drafts = 2` gives `2` iff `row2 < tmax`.
pub fn draft_count(max_drafts: usize, chain: bool, row2: usize, tmax: usize) -> usize {
    if !chain {
        return 1;
    }
    max_drafts
        .min((tmax + 1).saturating_sub(row2))
        .clamp(1, MTP_DRAFTS_MAX)
}

/// Whether a dense K6 projection of `mt` tokens takes the Wave 4 GEMV / Split-K path (`unmasked`: no R51 masked
/// indirect counts on the step; the Metal backend never masks).
pub fn k6_m6_eligible(k6_m6: bool, mt: usize, unmasked: bool) -> bool {
    k6_m6 && unmasked && (4..=crate::eng::MMAX).contains(&mt)
}

/// `(input sp slot, output sp slot, phat f32 slot)` of draft `d_k` (`k >= 2`) in a chain whose `d1` sits at `sp_d1`:
/// `d_k` consumes `d_{k-1}` and writes slot `sp_d1 + k - 1` / confidence `k - 1` (`d2` = the baseline `(12, 13, 1)`
/// host and `(MMAX, MMAX + 1, 1)` fused mapping).
pub fn chain_io(sp_d1: usize, k: usize) -> (usize, usize, usize) {
    assert!((2..=MTP_DRAFTS_MAX).contains(&k), "chain draft d{k}");
    (sp_d1 + k - 2, sp_d1 + k - 1, k - 1)
}

/// Control block that `d_k` (`k in 3..=5`) runs on: one of the reserved tail blocks.
pub fn chain_ctl_block(nslot: usize, k: usize) -> usize {
    assert!((3..=MTP_DRAFTS_MAX).contains(&k), "chain draft d{k}");
    nslot - CHAIN_CTL_TAIL + (k - 3)
}

/// Whether the step's next block `c2` (the `d2` block) stays below every reserved chain block.
pub fn chain_blocks_free(c2: usize, tmax: usize, nslot: usize) -> bool {
    nslot >= tmax + CHAIN_CTL_TAIL + 1 && c2 < nslot - CHAIN_CTL_TAIL
}

/// Drafts the fused GPU path (`run_mx_greedy_fused_mtp`) encodes after a `w`-token verify at `(c, pos)`.
/// `max_drafts == 1` returns `1` (`d1` only); `max_drafts == 2` is the baseline (`d1` + unconditional `d2`;
/// `mtp_step_fits` keeps `pos + w + 2 <= tmax`).
/// Otherwise `d_k` writes MTP KV row `pos' + k - 2 <= pos + w + k - 2`, clamped by [`draft_count`] on that upper
/// bound so every row stays `< tmax` even at `A = w`, and by the free reserved control blocks.
pub fn fused_draft_count(
    max_drafts: usize,
    c: usize,
    pos: usize,
    w: usize,
    tmax: usize,
    nslot: usize,
) -> usize {
    if max_drafts <= MTP_DRAFTS_DEFAULT {
        return max_drafts;
    }
    if !chain_blocks_free(c + 1, tmax, nslot) {
        return MTP_DRAFTS_DEFAULT;
    }
    draft_count(max_drafts, true, pos + w, tmax).max(MTP_DRAFTS_DEFAULT)
}

/// Whether the fused GPU path's upper-bound host hint (`pos + w + k - 2`) can cross the QSA dense/sparse boundary
/// `(row + 1) / 4 > topk` relative to the minimum committed row (`pos + k - 1`) for any draft `k in 2..=max_drafts`
/// when Wave 4 `max_drafts > 2` or adaptive depth (`adapt_enabled`) is active (R1-M1 / Wave 5 R1-M1). Routing those
/// rare boundary-crossing steps through host commit keeps fused and host draft attention reductions bit-identical even
/// under `Q38_QSA_SPLIT > 0`.
pub fn fused_tail_crosses_qsa_boundary(
    max_drafts: usize,
    pos: usize,
    w: usize,
    topk: usize,
    adapt_enabled: bool,
) -> bool {
    if max_drafts < 2 || w <= 1 || (!adapt_enabled && max_drafts <= MTP_DRAFTS_DEFAULT) {
        return false;
    }
    (2..=max_drafts).any(|k| {
        let lo = pos + k - 1;
        let hi = pos + w + k - 2;
        ((lo + 1) / 4 > topk) != ((hi + 1) / 4 > topk)
    })
}

/// Drafts a host path (`ensure_mtp_seeded` / `run_cb_mtp_refresh`) encodes: `d2` block `c2` at exact row `row2`;
/// `chain = false` asks for `d1` only (baseline `want_d2 = false`).
pub fn host_draft_count(
    max_drafts: usize,
    chain: bool,
    c2: usize,
    row2: usize,
    tmax: usize,
    nslot: usize,
) -> usize {
    let n = draft_count(max_drafts, chain, row2, tmax);
    if n > MTP_DRAFTS_DEFAULT && !chain_blocks_free(c2, tmax, nslot) {
        MTP_DRAFTS_DEFAULT
    } else {
        n
    }
}

/// Kernel names in `wave4_mtp.metal`.
pub const WAVE4_MTP_KERNELS: [&str; 1] = ["k_w4_mtp_ctlx"];

/// The standalone `wave4_mtp.metal` library. `k_w4_mtp_ctlx` copies the `CTLW`-word control block `src` (the `d2`
/// block `c + 1`, whose `pos'` the fused path's `k_acceptx` wrote on the GPU) to a reserved tail block `dst` with
/// `dst[0] = src[0] + off`: the MTP layer of `d_k` then writes / attends MTP KV row `pos' + k - 2` at RoPE position
/// `pos' + k - 2 + ctl[2]` while `ctl[c + 1]` (read by the next verify step) stays untouched.
pub fn wave4_mtp_msl() -> String {
    format!(
        r#"// ADR-0003 Metal Wave 4 MTP draft chain (EVORUN_METAL_MTP_MAX_DRAFTS > 2).
#include <metal_stdlib>
using namespace metal;

// Grid: 1 x 32 threads. dst = src (CTLW words) with dst[0] = src[0] + off.
kernel void k_w4_mtp_ctlx(device const uint* src [[buffer(0)]], device uint* dst [[buffer(1)]],
    constant uint& off [[buffer(2)]], uint tid [[thread_position_in_grid]]) {{
  if (tid >= {ctlw}u) return;
  dst[tid] = (tid == 0u) ? (src[0] + off) : src[tid];
}}
"#,
        ctlw = crate::eng::CTLW
    )
}

#[cfg(test)]
#[path = "wave4_tests.rs"]
mod tests;
