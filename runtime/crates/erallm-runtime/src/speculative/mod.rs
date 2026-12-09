//! Pure-Rust speculative decoding control & hybrid prefix-cache index (`#![forbid(unsafe_code)]`):
//! - [`SpecCostGate`]: EMA cost-per-token gate with serial probe, 2-strike backoff & reprobe
//!   (direct Rust port of `sushi/src/spec_cost_gate.zig`).
//! - [`PromptLookupDrafter`]: deterministic suffix 3-gram hash ring + optional SOTA online suffix
//!   automaton (exact longest-suffix match), `crosses_line` rule, and [`CopyBackoff`].
//! - [`RoundCostTable`]: online per-width (`w in 1..=6`) x KV-bucket wall-ms calibration with
//!   `epoch_moved` contention rejection and zero-dependency JSON persistence.
//! - [`DinkelbachDepthSelector`]: exact `argmax_{w} E[tokens | w] / C(w)` verify-width selector.
//! - [`PrefixCacheIndex`]: byte-bounded LRU prefix index supporting exact and longest-prefix hits.

pub mod cost_gate;
pub mod pld;
#[cfg(test)]
pub(crate) mod pld_ngram_ref;
pub mod prefix;
pub mod round_cost;
mod round_cost_json;
mod sam;
#[cfg(test)]
mod sam_bench_tests;

pub use cost_gate::{SpecCostGate, SpecGateConfig, SpecGateMode};
pub use pld::{PldGuardConfig, PldMatch, PromptLookupDrafter};
pub use prefix::PrefixCacheIndex;
pub use round_cost::{
    RoundCostCell, RoundCostTable, RoundCostVerdict, QWEN4_CUDA_PRIOR, QWEN4_METAL_NAX_PRIOR,
    QWEN4_METAL_SIMD_PRIOR, ROUND_COST_BUCKETS, ROUND_COST_BUCKET_EDGES, ROUND_COST_BUCKET_NAMES,
};

/// Exponential backoff controller for losing PLD copy proposals (`sushi/src/mtp_lookup.zig`).
#[derive(Clone, Debug)]
pub struct CopyBackoff {
    owed: u32,
    period: u32,
    edge: f64,
    stage_ms_per_token: f64,
    kept_ema: f64,
    whole_streak: u8,
    wide_after: u8,
}

impl Default for CopyBackoff {
    fn default() -> Self {
        Self::new()
    }
}

impl CopyBackoff {
    /// Maximum backoff period in rounds.
    pub const MAX_PERIOD: u32 = 16;
    /// Maximum consecutive wide rounds after a long match.
    pub const MAX_WIDE_AFTER: u8 = 16;
    const DECAY: f64 = 0.80;

    /// Fresh backoff state.
    pub fn new() -> Self {
        Self {
            owed: 0,
            period: 1,
            edge: 0.0,
            stage_ms_per_token: 12.0,
            kept_ema: 5.0,
            whole_streak: 0,
            wide_after: 2,
        }
    }
    /// Reset to the initial state.
    pub fn reset(&mut self) {
        *self = Self::new();
    }
    /// Reset after a long prompt-lookup match.
    pub fn reset_on_long_match(&mut self) {
        self.owed = 0;
        self.period = 1;
        self.edge = self.edge.max(0.0);
    }
    /// Rounds still owed before the next copy attempt.
    pub fn owed(&self) -> u32 {
        self.owed
    }
    /// Current backoff period.
    pub fn period(&self) -> u32 {
        self.period
    }
    /// Smoothed copy edge estimate (ms saved per round).
    pub fn edge(&self) -> f64 {
        self.edge
    }
    /// Consume one round; returns whether a copy may run.
    pub fn take(&mut self) -> bool {
        if self.owed == 0 {
            return true;
        }
        self.owed -= 1;
        false
    }
    /// Draft width to use given the cap and the narrow width.
    pub fn width(&self, cap: usize, narrow: usize) -> usize {
        let near = cap.min(narrow);
        if self.whole_streak == 0 {
            near.min((self.kept_ema.max(0.0).ceil() as usize).saturating_add(2))
        } else if self.whole_streak < self.wide_after {
            near
        } else {
            cap
        }
    }
    /// Observe a staged (non-copy) round.
    pub fn observe_stage(&mut self, tokens: usize, elapsed_ms: f64) {
        if tokens > 0 && elapsed_ms.is_finite() && elapsed_ms > 0.0 {
            self.stage_ms_per_token = Self::DECAY * self.stage_ms_per_token
                + (1.0 - Self::DECAY) * (elapsed_ms / (tokens as f64));
        }
    }
    /// Observe a copy round.
    pub fn observe_copy(&mut self, drafted: usize, kept: usize, elapsed_ms: f64, narrow: usize) {
        let (kept, landed) = self.record_kept(drafted, kept);
        if drafted > narrow {
            self.wide_after = if landed {
                2
            } else {
                self.wide_after.saturating_mul(2).min(Self::MAX_WIDE_AFTER)
            };
        }
        if elapsed_ms.is_finite() && elapsed_ms > 0.0 {
            self.update_edge((1.0 + (kept as f64)) * self.stage_ms_per_token - elapsed_ms);
        }
    }
    /// Observe draft acceptance.
    pub fn observe_outcome(&mut self, drafted: usize, accepted: usize) {
        if drafted == 0 {
            return;
        }
        let (kept, _) = self.record_kept(drafted, accepted);
        self.update_edge((kept as f64) - 0.35 * (drafted as f64));
    }
    fn record_kept(&mut self, drafted: usize, kept: usize) -> (usize, bool) {
        let kept = kept.min(drafted);
        let landed = drafted > 0 && kept == drafted;
        self.kept_ema = 0.7 * self.kept_ema + 0.3 * (kept as f64);
        self.whole_streak = if landed {
            self.whole_streak.saturating_add(1)
        } else {
            0
        };
        (kept, landed)
    }
    fn update_edge(&mut self, saved: f64) {
        self.edge = Self::DECAY * self.edge + (1.0 - Self::DECAY) * saved;
        if self.edge < 0.0 {
            self.owed = self.period;
            self.period = self.period.saturating_mul(2).min(Self::MAX_PERIOD);
        } else {
            self.period = 1;
        }
    }
}

/// Dinkelbach optimal verify-width selector: `argmax_{w in allowed} E[tokens | w] / C(w)`.
#[derive(Clone, Copy, Debug)]
pub struct DinkelbachDepthSelector {
    /// Relative per-step cost `C(w)` for `w = 1..=6` (index `w - 1`).
    pub step_costs: [f64; 6],
    /// Calibration exponent on MTP max-softmax confidence (`p_hat ^ alpha`).
    pub confidence_alpha: f64,
    /// Assumed per-token acceptance probability `q` for PLD continuation tokens (`k >= 3`).
    pub pld_q: f64,
}

impl Default for DinkelbachDepthSelector {
    fn default() -> Self {
        Self {
            step_costs: QWEN4_CUDA_PRIOR,
            confidence_alpha: 1.0,
            pld_q: 0.72,
        }
    }
}

impl DinkelbachDepthSelector {
    /// Construct a selector from an explicit `C(1..=6)` cost table.
    pub fn new(step_costs: [f64; 6]) -> Self {
        Self {
            step_costs,
            ..Self::default()
        }
    }

    /// Select optimal verify width `w in {1, 2, 3, 4, 6}` given available drafts `max_w <= 6`
    /// and MTP max-softmax confidences `mtp_probs` (`len <= 2`).
    pub fn select_width(&self, max_w: usize, mtp_probs: &[f32]) -> usize {
        let cap = max_w.clamp(1, 6);
        let p1 = mtp_probs.first().copied().unwrap_or(0.0).clamp(0.0, 1.0) as f64;
        let p2 = mtp_probs.get(1).copied().unwrap_or(0.0).clamp(0.0, 1.0) as f64;
        let c1 = p1.powf(self.confidence_alpha);
        let c2 = p2.powf(self.confidence_alpha);

        let mut expected = [0.0f64; 7];
        expected[1] = 1.0;
        let mut prod = 1.0;
        for w in 2..=cap {
            let p_k = match w {
                2 => c1,
                3 => c2,
                _ => self.pld_q,
            };
            prod *= p_k;
            expected[w] = expected[w - 1] + prod;
        }

        let mut best_w = 1usize;
        let mut best_ratio = expected[1] / self.step_costs[0].max(1e-6);
        for &w in &[2usize, 3, 4, 6] {
            if w <= cap {
                let ratio = expected[w] / self.step_costs[w - 1].max(1e-6);
                if ratio > best_ratio {
                    best_ratio = ratio;
                    best_w = w;
                }
            }
        }
        best_w
    }

    /// SOTA Dinkelbach verify-width selector over ALL `w in 1..=6` (including `w = 5`),
    /// reading live KV-bucketed costs from `table` when provided and enforcing `max_mtp_ctx`.
    pub fn choose_width_v2(
        &self,
        p_hat: &[f32],
        pld_len: usize,
        kv_len: usize,
        table: Option<&RoundCostTable>,
        max_mtp_ctx: Option<usize>,
    ) -> usize {
        if max_mtp_ctx.is_some_and(|limit| kv_len > limit) {
            return 1;
        }
        let mtp_len = p_hat.len().min(5);
        let cap = (1usize + mtp_len + pld_len.min(5)).clamp(1, 6);
        let costs = table.map_or(self.step_costs, |t| t.costs_for_kv(kv_len));
        let pld_q = self.pld_q.clamp(0.0, 1.0);

        let mut expected = [0.0f64; 7];
        expected[1] = 1.0;
        let mut prod = 1.0;
        for w in 2..=cap {
            let draft_idx = w - 2;
            let p_k = if draft_idx < mtp_len {
                (p_hat[draft_idx].clamp(0.0, 1.0) as f64).powf(self.confidence_alpha)
            } else {
                pld_q
            };
            prod *= p_k;
            expected[w] = expected[w - 1] + prod;
        }

        let mut best_w = 1usize;
        let mut best_ratio = expected[1] / costs[0].max(1e-6);
        for w in 2..=cap {
            let ratio = expected[w] / costs[w - 1].max(1e-6);
            if ratio > best_ratio {
                best_ratio = ratio;
                best_w = w;
            }
        }
        best_w
    }

    /// Update online `pld_q` acceptance probability EMA from observed PLD draft/accept counts.
    pub fn observe_pld_outcome(&mut self, drafted: usize, accepted: usize) {
        if drafted == 0 {
            return;
        }
        const BETA: f64 = 0.20;
        let rate = (accepted.min(drafted) as f64) / (drafted as f64);
        self.pld_q = ((1.0 - BETA) * self.pld_q + BETA * rate).clamp(0.05, 0.98);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dinkelbach_selects_m1_when_low_confidence_and_m6_when_high() {
        let sel = DinkelbachDepthSelector::default();
        assert_eq!(sel.select_width(6, &[0.05, 0.05]), 1);
        assert_eq!(sel.select_width(6, &[0.95, 0.90]), 6);
        assert_eq!(sel.select_width(3, &[0.95, 0.90]), 3);
    }
}
