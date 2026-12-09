//! Speculative candidate construction, backend width strategy selection, greedy acceptance
//! counting, and sampled-spec rejection + stop-ID truncation helpers (`#![forbid(unsafe_code)]`).

use crate::error::{Result, RuntimeError};
use crate::sampler::SplitMix64;
use crate::speculative::{DinkelbachDepthSelector, RoundCostTable};
use crate::speculative_sampling::speculative_rejection_sample_point_mass;

use super::config::SpecWidthPolicy;
use super::controller::{AutoWidthStrategy, SpecController};

impl SpecController {
    /// Build greedy verify candidates `[anchor, d1, ..., d_{w-1}]` (`len in 1..=6`).
    pub fn build_candidates(
        &mut self,
        anchor: u32,
        vocab_size: usize,
        hw_max_cap: usize,
    ) -> Vec<u32> {
        let cap = self
            .max_seq
            .saturating_sub(self.cur_pos)
            .min(hw_max_cap)
            .min(6);
        self.build_candidates_inner(anchor, vocab_size, cap, self.env_cfg.enable_gate)
    }

    /// Build deterministic verify candidates for `temperature > 0` speculative rejection sampling.
    ///
    /// Strictly wall-clock immune: never consults `SpecCostGate`, `RoundCostTable`, or `CopyBackoff`
    /// timing so seeded requests execute identical lane schedules and `SplitMix64` draws.
    pub fn build_sampled_candidates(
        &mut self,
        anchor: u32,
        vocab_size: usize,
        hw_max_cap: usize,
        max_emit: usize,
    ) -> Vec<u32> {
        let cap = self
            .max_seq
            .saturating_sub(self.cur_pos)
            .min(hw_max_cap)
            .min(max_emit)
            .min(6);
        self.build_candidates_inner(anchor, vocab_size, cap, false)
    }

    fn build_candidates_inner(
        &mut self,
        anchor: u32,
        vocab_size: usize,
        max_cap: usize,
        use_wall_clock: bool,
    ) -> Vec<u32> {
        self.last_mtp_drafted = 0;
        self.last_pld_drafted = 0;
        if max_cap <= 1 || !self.spec_enabled() {
            return vec![anchor];
        }
        let target_w = match self.env_cfg.width_policy {
            SpecWidthPolicy::Fixed(w) => w.min(max_cap),
            SpecWidthPolicy::Auto => {
                if self.mtp_ctx_exceeded() || (use_wall_clock && !self.gate_allows_spec()) {
                    return vec![anchor];
                }
                max_cap
            }
        };
        if target_w <= 1 {
            return vec![anchor];
        }

        let mut cand = Vec::with_capacity(6);
        cand.push(anchor);
        let mut mtp_count = 0usize;
        let mut pld_count = 0usize;
        let mut used_pld_first = false;
        let mut pld_backoff_blocked = false;
        if self.env_cfg.enable_pld_first && self.env_cfg.enable_pld && target_w >= 3 {
            let max_extra = target_w - 1;
            let probe = self.pld.extend_guarded_deterministic(&cand, max_extra);
            let mut pld_cand = Vec::with_capacity(target_w);
            pld_cand.push(anchor);
            for tok in probe {
                if pld_cand.len() < target_w && (tok as usize) < vocab_size {
                    pld_cand.push(tok);
                }
            }
            let p_cnt = pld_cand.len() - 1;
            let mtp_veto = self.has_mtp
                && !self.pending_drafts.is_empty()
                && p_cnt >= 1
                && self.pending_drafts[0] != pld_cand[1]
                && self.pending_probs.first().copied().unwrap_or(0.0) >= 0.75;
            if p_cnt >= 2 && !mtp_veto {
                let p_w = self.select_auto_width(&pld_cand, 0, p_cnt, use_wall_clock);
                if p_w >= 2 || self.pending_drafts.is_empty() {
                    if !use_wall_clock || !self.pld.has_sota_guards() {
                        cand = pld_cand;
                        pld_count = p_cnt;
                        used_pld_first = true;
                    } else {
                        let ext = self.pld.extend(&cand, max_extra);
                        for tok in ext {
                            if cand.len() < target_w && (tok as usize) < vocab_size {
                                cand.push(tok);
                                pld_count += 1;
                            }
                        }
                        if pld_count >= 2 {
                            used_pld_first = true;
                        } else {
                            cand.truncate(1);
                            pld_count = 0;
                            pld_backoff_blocked = true;
                        }
                    }
                }
            }
        }
        if !used_pld_first {
            for &d in &self.pending_drafts {
                if cand.len() >= target_w || (d as usize) >= vocab_size {
                    break;
                }
                cand.push(d);
                mtp_count += 1;
            }
            if self.env_cfg.enable_pld && !pld_backoff_blocked && cand.len() < target_w {
                let need = target_w - cand.len();
                let ext = if use_wall_clock || !self.pld.has_sota_guards() {
                    self.pld.extend(&cand, need)
                } else {
                    self.pld.extend_guarded_deterministic(&cand, need)
                };
                for tok in ext {
                    if cand.len() < target_w && (tok as usize) < vocab_size {
                        cand.push(tok);
                        pld_count += 1;
                    }
                }
            }
        }

        let pld_mtp_confirm = used_pld_first
            && self.has_mtp
            && pld_count >= 1
            && self.pending_drafts.first().copied() == cand.get(1).copied()
            && !self.pending_probs.is_empty();
        let (sel_mtp, sel_pld) = if pld_mtp_confirm {
            (1, pld_count - 1)
        } else {
            (mtp_count, pld_count)
        };
        let chosen_w = self.select_auto_width(&cand, sel_mtp, sel_pld, use_wall_clock);
        cand.truncate(chosen_w.max(1));
        let drafted_total = cand.len().saturating_sub(1);
        self.last_mtp_drafted = drafted_total.min(mtp_count);
        self.last_pld_drafted = drafted_total.saturating_sub(self.last_mtp_drafted);
        cand
    }

    fn select_auto_width(
        &self,
        cand: &[u32],
        mtp_count: usize,
        pld_count: usize,
        use_wall_clock: bool,
    ) -> usize {
        match self.env_cfg.width_policy {
            SpecWidthPolicy::Fixed(w) => w.min(cand.len()),
            SpecWidthPolicy::Auto => {
                let probs: &[f32] = if self.has_mtp && !self.pending_probs.is_empty() {
                    &self.pending_probs[..mtp_count.min(self.pending_probs.len())]
                } else {
                    &[]
                };
                match self.width_strategy() {
                    AutoWidthStrategy::MetalBaselineMtpFloor => {
                        let mtp_base = (1 + mtp_count).min(cand.len());
                        if self.has_mtp && !probs.is_empty() {
                            if cand.len() > mtp_base {
                                self.prior_selector()
                                    .select_width(cand.len(), probs)
                                    .max(mtp_base)
                                    .min(cand.len())
                            } else {
                                mtp_base
                            }
                        } else if cand.len() >= 2 {
                            cand.len()
                        } else {
                            1
                        }
                    }
                    strategy @ (AutoWidthStrategy::V2AllWidths
                    | AutoWidthStrategy::V2FusedMtpFloor) => {
                        let prior;
                        let (sel, table) = if use_wall_clock {
                            (
                                &self.depth,
                                self.env_cfg.enable_gate.then_some(&self.round_cost),
                            )
                        } else {
                            prior = self.prior_selector();
                            (&prior, None)
                        };
                        let raw_w = sel.choose_width_v2(
                            probs,
                            pld_count,
                            self.cur_pos,
                            table,
                            self.env_cfg.max_mtp_ctx,
                        );
                        let floor = strategy == AutoWidthStrategy::V2FusedMtpFloor
                            && mtp_count >= 1
                            && cand.len() >= 2;
                        let w = if floor && raw_w < 2 {
                            v2_floor_width(
                                sel,
                                probs,
                                pld_count,
                                self.cur_pos,
                                table,
                                self.env_cfg.max_mtp_ctx,
                            )
                        } else {
                            raw_w
                        };
                        w.min(cand.len())
                    }
                }
            }
        }
    }

    /// Exact greedy acceptance count `A in 1..=cand.len()` comparing `cand[1..]` vs `greedy[..m-1]`.
    pub fn count_accepted(cand: &[u32], greedy: &[u32]) -> usize {
        let m = cand.len().min(greedy.len());
        let mut a = 1usize;
        for k in 0..m.saturating_sub(1) {
            if cand[k + 1] == greedy[k] {
                a += 1;
            } else {
                break;
            }
        }
        a
    }

    fn prior_selector(&self) -> DinkelbachDepthSelector {
        DinkelbachDepthSelector {
            step_costs: self.prior_costs(),
            confidence_alpha: self.depth.confidence_alpha,
            pld_q: self.default_pld_q(),
        }
    }
}

/// Dinkelbach width restricted to `w in 2..=cap` (same expected-accept / cost model and strict-`>` first-max tie rule as
/// [`DinkelbachDepthSelector::choose_width_v2`], so it equals that choice whenever the unrestricted optimum is `>= 2`).
/// Honors the `max_mtp_ctx` guard (`1`, as `choose_width_v2`). Draft slots without a `p_hat` use `pld_q`.
pub(super) fn v2_floor_width(
    sel: &DinkelbachDepthSelector,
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
    let cap = (1usize + mtp_len + pld_len.min(5)).clamp(2, 6);
    let costs = table.map_or(sel.step_costs, |t| t.costs_for_kv(kv_len));
    let pld_q = sel.pld_q.clamp(0.0, 1.0);
    let mut expected = [0.0f64; 7];
    expected[1] = 1.0;
    let mut prod = 1.0;
    for w in 2..=cap {
        let draft_idx = w - 2;
        let p_k = if draft_idx < mtp_len {
            (p_hat[draft_idx].clamp(0.0, 1.0) as f64).powf(sel.confidence_alpha)
        } else {
            pld_q
        };
        prod *= p_k;
        expected[w] = expected[w - 1] + prod;
    }
    let mut best_w = 2usize;
    let mut best_ratio = expected[2] / costs[1].max(1e-6);
    for w in 3..=cap {
        let ratio = expected[w] / costs[w - 1].max(1e-6);
        if ratio > best_ratio {
            best_ratio = ratio;
            best_w = w;
        }
    }
    best_w
}

/// Run exact point-mass speculative rejection sampling over flat FP32 logits, truncate at the
/// first `stop_ids` match, and return `(emitted_tokens, allow_next_drafts)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn sample_and_truncate_spec_tokens(
    cand: &[u32],
    flat_logits: &[f32],
    total_logits: usize,
    vocab: usize,
    temperature: f32,
    top_p: f32,
    max_emit: usize,
    stop_ids: &[u32],
    rng: &mut SplitMix64,
) -> Result<(Vec<u32>, bool)> {
    if flat_logits.len() < total_logits {
        return Err(RuntimeError::Runtime(format!(
            "verify logits slice too short: {} < {total_logits}",
            flat_logits.len()
        )));
    }
    let mut spec_out = speculative_rejection_sample_point_mass(
        &cand[1..],
        &flat_logits[..total_logits],
        vocab,
        temperature,
        top_p,
        rng,
    )?;
    let stop_hit = if let Some(stop_idx) = spec_out.tokens.iter().position(|t| stop_ids.contains(t))
    {
        spec_out.tokens.truncate(stop_idx + 1);
        true
    } else {
        false
    };
    let allow_next_drafts = !stop_hit && spec_out.tokens.len() < max_emit;
    Ok((spec_out.tokens, allow_next_drafts))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::super::config::{SpecEnvConfig, METAL_SPEC_ENV_NAMES};
    use super::super::controller::SpecControllerConfig;
    use super::super::health::ContentionTracker;
    use super::*;

    const PRIOR: [f64; 6] = [10.10, 12.10, 14.20, 17.20, 19.10, 20.40];

    fn ctrl(strategy: AutoWidthStrategy, pld_q: f64) -> SpecController {
        let env_cfg = SpecEnvConfig::from_lookup(&METAL_SPEC_ENV_NAMES, |_| None).unwrap();
        let mut c = SpecController::new(
            SpecControllerConfig {
                env_cfg,
                has_mtp: true,
                can_spec_verify: true,
                max_seq: 4096,
                prior_costs: PRIOR,
                default_pld_q: pld_q,
                width_strategy: strategy,
            },
            Arc::new(ContentionTracker::new()),
        );
        c.cur_pos = 100;
        c
    }

    fn pick(strategy: AutoWidthStrategy, drafts: &[u32], probs: &[f32]) -> (Vec<u32>, usize) {
        let mut c = ctrl(strategy, 0.85);
        c.set_pending_drafts(drafts.to_vec(), probs.to_vec());
        let cand = c.build_candidates(1, 1000, 6);
        (cand, c.last_mtp_drafted)
    }

    #[test]
    fn v2_fused_floor_low_confidence_with_mtp_drafts_never_picks_w1() {
        for probs in [[0.01f32, 0.01], [0.0, 0.0], [0.05, 0.02], [0.2, 0.01]] {
            let (base, _) = pick(AutoWidthStrategy::V2AllWidths, &[5, 6], &probs);
            let (fl, mtp) = pick(AutoWidthStrategy::V2FusedMtpFloor, &[5, 6], &probs);
            assert!(fl.len() >= 2, "floor picked {fl:?} for {probs:?}");
            assert_eq!(&fl[..2], &[1, 5]);
            assert!(mtp >= 1);
            if base.len() >= 2 {
                assert_eq!(
                    fl, base,
                    "floor must not change a w >= 2 choice ({probs:?})"
                );
            }
        }
        // Precondition of the fix: the unchanged V2AllWidths baseline does pick w = 1 here.
        assert_eq!(
            pick(AutoWidthStrategy::V2AllWidths, &[5, 6], &[0.01, 0.01]).0,
            vec![1]
        );
    }

    #[test]
    fn v2_fused_floor_without_mtp_drafts_still_allows_w1() {
        for strategy in [
            AutoWidthStrategy::V2AllWidths,
            AutoWidthStrategy::V2FusedMtpFloor,
        ] {
            // PLD-only candidates with a pessimistic pld_q: Dinkelbach picks w = 1 under both strategies.
            let c = ctrl(strategy, 0.05);
            assert_eq!(c.select_auto_width(&[1, 2, 3], 0, 2, false), 1);
            // No drafts at all: anchor only.
            let (cand, mtp) = pick(strategy, &[], &[]);
            assert_eq!((cand, mtp), (vec![1], 0));
        }
    }

    #[test]
    fn v2_fused_floor_high_confidence_picks_wide_and_matches_baseline() {
        let drafts = [5, 6, 7, 8, 9];
        let probs = [0.99f32; 5];
        let (base, _) = pick(AutoWidthStrategy::V2AllWidths, &drafts, &probs);
        let (fl, mtp) = pick(AutoWidthStrategy::V2FusedMtpFloor, &drafts, &probs);
        assert!(fl.len() > 2, "{fl:?}");
        assert_eq!(fl, base);
        assert_eq!(mtp, fl.len() - 1);
    }

    #[test]
    fn v2_all_widths_baseline_unchanged_and_floor_only_lifts_w1() {
        let grid = [0.0f32, 0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0];
        for &p0 in &grid {
            for &p1 in &grid {
                for pld in 0..=2usize {
                    let cand: Vec<u32> = (1..=(3 + pld) as u32).collect();
                    let probs = [p0, p1];
                    for use_wc in [false, true] {
                        let mut a = ctrl(AutoWidthStrategy::V2AllWidths, 0.85);
                        let mut f = ctrl(AutoWidthStrategy::V2FusedMtpFloor, 0.85);
                        a.pending_probs = probs.to_vec();
                        f.pending_probs = probs.to_vec();
                        let wa = a.select_auto_width(&cand, 2, pld, use_wc);
                        let wf = f.select_auto_width(&cand, 2, pld, use_wc);
                        // Baseline formula, verbatim: choose_width_v2(...).min(cand.len()).
                        let want = a
                            .prior_selector()
                            .choose_width_v2(&probs, pld, 100, None, None)
                            .min(cand.len());
                        if !use_wc {
                            assert_eq!(wa, want);
                        }
                        assert!(wf >= 2);
                        if wa >= 2 {
                            assert_eq!(wf, wa);
                        }
                        // mtp_count == 0: floor == baseline (w = 1 allowed).
                        a.pending_probs.clear();
                        f.pending_probs.clear();
                        assert_eq!(
                            f.select_auto_width(&cand, 0, pld, use_wc),
                            a.select_auto_width(&cand, 0, pld, use_wc)
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn v2_floor_width_matches_choose_width_v2_when_optimum_is_wide() {
        let sel = DinkelbachDepthSelector {
            step_costs: PRIOR,
            confidence_alpha: 1.0,
            pld_q: 0.85,
        };
        let grid = [0.0f32, 0.02, 0.15, 0.4, 0.6, 0.8, 0.95, 1.0];
        for &p0 in &grid {
            for &p1 in &grid {
                for &p2 in &grid {
                    for pld in 0..=5usize {
                        let probs = [p0, p1, p2];
                        let raw = sel.choose_width_v2(&probs, pld, 10, None, None);
                        let fl = v2_floor_width(&sel, &probs, pld, 10, None, None);
                        assert!((2..=6).contains(&fl));
                        if raw >= 2 {
                            assert_eq!(fl, raw, "{probs:?} pld={pld}");
                        }
                    }
                }
            }
        }
        // max_mtp_ctx guard is honored exactly as choose_width_v2.
        assert_eq!(v2_floor_width(&sel, &[0.9], 0, 50, None, Some(10)), 1);
        assert_eq!(v2_floor_width(&sel, &[], 0, 10, None, None), 2);
    }

    #[test]
    fn pld_sota_first_verified_suffix_priority_and_sampled_immunity() {
        let mut sota_env = SpecEnvConfig::from_lookup(&METAL_SPEC_ENV_NAMES, |k| {
            (k == "ERALLM_METAL_PLD_SOTA").then(|| "1".into())
        })
        .unwrap();
        assert!(sota_env.enable_pld_sota);
        let mk = |env: SpecEnvConfig| {
            let mut c = SpecController::new(
                SpecControllerConfig {
                    env_cfg: env,
                    has_mtp: true,
                    can_spec_verify: true,
                    max_seq: 4096,
                    prior_costs: [8.90, 10.60, 12.10, 13.60, 14.90, 16.00],
                    default_pld_q: 0.85,
                    width_strategy: AutoWidthStrategy::V2FusedMtpFloor,
                },
                Arc::new(ContentionTracker::new()),
            );
            c.cur_pos = 128;
            // Qualifying >=8-token cross-line suffix ending in [..., 198, 20, 21, 22, 30] -> continuation [40..44]
            c.pld.observe(&[
                10, 11, 12, 13, 198, 20, 21, 22, 30, 40, 41, 42, 43, 44, 99, 10, 11, 12, 13, 198,
                20, 21, 22, 30,
            ]);
            // MTP d1 confirms copy start while d2..d3 diverge (or low-confidence d1): PLD-first wins!
            c.set_pending_drafts(vec![40, 902, 903], vec![0.95, 0.90, 0.85]);
            c
        };
        let mut c_on = mk(sota_env.clone());
        let cand_on = c_on.build_candidates(30, 1000, 6);
        assert_eq!(cand_on, vec![30, 40, 41, 42, 43, 44]);
        assert_eq!((c_on.last_mtp_drafted, c_on.last_pld_drafted), (0, 5));

        // High-confidence disagreeing MTP d1 (copy-block exit) vetoes blind PLD copy.
        let mut c_veto = mk(sota_env.clone());
        c_veto.set_pending_drafts(vec![901, 902, 903], vec![0.95, 0.90, 0.85]);
        let cand_veto = c_veto.build_candidates(30, 1000, 6);
        assert_eq!(&cand_veto[..4], &[30, 901, 902, 903]);
        assert_eq!(c_veto.last_mtp_drafted, 3);

        // Low-confidence disagreeing MTP d1 still defers to qualifying PLD-first.
        c_veto.set_pending_drafts(vec![901, 902, 903], vec![0.40, 0.30, 0.20]);
        assert_eq!(
            c_veto.build_candidates(30, 1000, 6),
            vec![30, 40, 41, 42, 43, 44]
        );

        // Default-OFF (and CUDA default `enable_pld_sota=true, enable_pld_first=false`) keeps MTP-first unchanged.
        let mut cuda_like = sota_env.clone();
        cuda_like.enable_pld_first = false;
        let mut c_cuda = mk(cuda_like);
        assert_eq!(
            &c_cuda.build_candidates(30, 1000, 6)[..4],
            &[30, 40, 902, 903]
        );
        assert_eq!(c_cuda.last_mtp_drafted, 3);

        sota_env.enable_pld_sota = false;
        sota_env.enable_pld_first = false;
        let mut c_off = mk(sota_env);
        let cand_off = c_off.build_candidates(30, 1000, 6);
        assert_eq!(&cand_off[..4], &[30, 40, 902, 903]);
        assert_eq!(c_off.last_mtp_drafted, 3);

        // Sampled spec uses extend_guarded_deterministic and never mutates CopyBackoff.
        c_on.pld.observe_copy_round(5, 0, 16.0, 2);
        let owed_before = c_on.pld.copy_backoff().unwrap().owed();
        assert!(owed_before > 0);
        let sampled = c_on.build_sampled_candidates(30, 1000, 6, 6);
        assert_eq!(sampled, vec![30, 40, 41, 42, 43, 44]);
        assert_eq!(c_on.pld.copy_backoff().unwrap().owed(), owed_before);
        // Greedy backoff consumes at most 1 skip per step (no double-take on fallback to MTP).
        let after_backoff = c_on.build_candidates(30, 1000, 6);
        assert_eq!(&after_backoff[..4], &[30, 40, 902, 903]);
        assert_eq!(c_on.pld.copy_backoff().unwrap().owed(), owed_before - 1);
    }
}
