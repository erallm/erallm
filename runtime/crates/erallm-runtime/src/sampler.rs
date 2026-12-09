//! Deterministic cross-platform token sampler (`SplitMix64` + FP64 softmax + nucleus `top_p`,
//! deterministic repetition/presence/frequency penalties, and FP64 `log_softmax` logprobs).

use std::collections::HashMap;

use crate::error::{Result, RuntimeError};
use crate::types::{SamplingParams, TokenLogprob, MAX_TOP_LOGPROBS};

/// Default non-zero SplitMix64 seed when caller specifies `rng_seed == 0`.
pub const DEFAULT_RNG_SEED: u64 = 0x9E37_79B9_7F4A_7C15;

/// Deterministic SplitMix64 pseudo-random number generator shared identically across all backends.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Initialize from `seed` (mapping `0` to [`DEFAULT_RNG_SEED`]) with one warm-up mixing round.
    pub fn from_seed(seed: u64) -> Self {
        let mut rng = Self {
            state: if seed != 0 { seed } else { DEFAULT_RNG_SEED },
        };
        let _ = rng.next_u64();
        rng
    }

    /// Generate the next 64-bit unsigned integer.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Generate a uniform `f64` in `[0.0, 1.0)` with full 53-bit mantissa precision.
    #[inline]
    pub fn next_f64_unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / 9_007_199_254_740_992.0)
    }
}

/// Deterministic argmax over FP32 logits (ignores NaN/Inf; lowest token ID breaks ties).
pub fn argmax_logits(logits: &[f32]) -> Result<u32> {
    if logits.is_empty() {
        return Err(RuntimeError::Runtime(
            "argmax_logits received empty logits slice".into(),
        ));
    }
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    let mut found_finite = false;
    for (idx, &val) in logits.iter().enumerate() {
        if val.is_finite() && (!found_finite || val > best_val) {
            best_val = val;
            best_idx = idx;
            found_finite = true;
        }
    }
    u32::try_from(best_idx)
        .map_err(|_| RuntimeError::Runtime(format!("token index {best_idx} exceeds u32::MAX")))
}

/// Shared normalized target distribution representation used identically by [`sample_logits`]
/// and [`crate::speculative_sampling::target_probs_into`] so nucleus boundary inclusion never diverges.
pub(crate) enum TargetDistribution {
    /// Deterministic point mass at one token ID (greedy temperature or degenerate non-finite logits).
    PointMass(u32),
    /// Nucleus-truncated entries `(prob, token_id)` sorted descending by `prob`, ascending by ID,
    /// where `prob` uses the exact `w * (1.0 / sum_p)` scaling and sums to `kept_sum`.
    Nucleus {
        entries: Vec<(f64, u32)>,
        kept_sum: f64,
    },
    /// Full-vocabulary probabilities (`w * (1.0 / sum_p)`) when `top_p == 1.0`.
    Full(Vec<f64>),
}

/// Compute the canonical target distribution for `(logits, temperature, top_p)`.
pub(crate) fn compute_target_distribution(
    logits: &[f32],
    temperature: f32,
    top_p: f32,
) -> Result<TargetDistribution> {
    if logits.is_empty() {
        return Err(RuntimeError::Runtime(
            "sample_logits received empty logits slice".into(),
        ));
    }
    if !temperature.is_finite() || temperature < 0.0 {
        return Err(RuntimeError::InvalidInput(format!(
            "temperature must be finite and >= 0.0, got {temperature}"
        )));
    }
    if !top_p.is_finite() || top_p <= 0.0 || top_p > 1.0 {
        return Err(RuntimeError::InvalidInput(format!(
            "top_p must be finite in (0.0, 1.0], got {top_p}"
        )));
    }
    if temperature <= 1e-6 {
        return Ok(TargetDistribution::PointMass(argmax_logits(logits)?));
    }

    let inv_t = 1.0f64 / f64::from(temperature);
    let mut max_scaled = f64::NEG_INFINITY;
    for &x in logits {
        if x.is_finite() {
            let s = f64::from(x) * inv_t;
            if s > max_scaled {
                max_scaled = s;
            }
        }
    }
    if !max_scaled.is_finite() {
        return Ok(TargetDistribution::PointMass(0));
    }

    let mut probs = vec![0.0f64; logits.len()];
    let mut sum_p = 0.0f64;
    for (slot, &x) in probs.iter_mut().zip(logits.iter()) {
        if x.is_finite() {
            let p = (f64::from(x) * inv_t - max_scaled).exp();
            *slot = p;
            sum_p += p;
        }
    }
    if !sum_p.is_finite() || sum_p <= 0.0 {
        return Ok(TargetDistribution::PointMass(0));
    }
    let inv_sum = 1.0 / sum_p;
    for p in &mut probs {
        *p *= inv_sum;
    }

    if top_p < 1.0 {
        let mut active: Vec<(f64, u32)> = probs
            .iter()
            .enumerate()
            .filter_map(|(idx, &p)| (p > 0.0).then_some((p, idx as u32)))
            .collect();
        if active.is_empty() {
            return Ok(TargetDistribution::PointMass(0));
        }
        active.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        let threshold = f64::from(top_p);
        let mut kept_sum = 0.0f64;
        let mut keep_cnt = 0usize;
        for (k, &(p, _)) in active.iter().enumerate() {
            if k > 0 && kept_sum >= threshold {
                break;
            }
            kept_sum += p;
            keep_cnt = k + 1;
        }
        active.truncate(keep_cnt);
        return Ok(TargetDistribution::Nucleus {
            entries: active,
            kept_sum,
        });
    }

    Ok(TargetDistribution::Full(probs))
}

/// Sample one token ID from FP32 `logits` using `temperature`, nucleus `top_p`, and `rng`.
///
/// - When `temperature <= 1e-6`, performs exact deterministic argmax without advancing `rng`.
/// - When `temperature > 1e-6`, computes FP64 stabilized softmax, applies nucleus `top_p`
///   truncation (descending probability, ascending token ID tie-break), and draws with `rng`.
pub fn sample_logits(
    logits: &[f32],
    temperature: f32,
    top_p: f32,
    rng: &mut SplitMix64,
) -> Result<u32> {
    match compute_target_distribution(logits, temperature, top_p)? {
        TargetDistribution::PointMass(tok) => Ok(tok),
        TargetDistribution::Nucleus { entries, kept_sum } => {
            let target = rng.next_f64_unit() * kept_sum;
            let mut cdf = 0.0f64;
            for &(p, idx) in &entries {
                cdf += p;
                if cdf >= target {
                    return Ok(idx);
                }
            }
            Ok(entries[entries.len() - 1].1)
        }
        TargetDistribution::Full(probs) => {
            let u = rng.next_f64_unit();
            let mut cdf = 0.0f64;
            let mut last_nonzero = 0usize;
            for (idx, &p) in probs.iter().enumerate() {
                if p > 0.0 {
                    last_nonzero = idx;
                    cdf += p;
                    if cdf >= u {
                        return Ok(idx as u32);
                    }
                }
            }
            Ok(last_nonzero as u32)
        }
    }
}

/// Sparse deterministic token-occurrence tracker for repetition, presence, and frequency penalties.
///
/// Tracks `(in_prompt, gen_count)` per distinct token ID so:
/// - `repetition_penalty` applies to `prompt_ids U generated_ids` (Keskar / HF / vLLM semantics).
/// - `presence_penalty` and `frequency_penalty` apply strictly to `generated_ids` (OpenAI spec).
///
/// Performs zero heap allocations when `active == false`.
#[derive(Clone, Debug, Default)]
pub struct PenaltyTracker {
    active: bool,
    counts: HashMap<u32, (bool, u32)>,
}

impl PenaltyTracker {
    /// Initialize from `prompt_ids`. Allocates nothing when `active == false`.
    pub fn new(prompt_ids: &[u32], active: bool) -> Self {
        if !active {
            return Self {
                active: false,
                counts: HashMap::new(),
            };
        }
        let mut counts = HashMap::with_capacity(prompt_ids.len());
        for &tok in prompt_ids {
            counts.entry(tok).or_insert((true, 0));
        }
        Self { active, counts }
    }

    /// Record one committed generated token.
    pub fn record_generated(&mut self, token_id: u32) {
        if !self.active {
            return;
        }
        let entry = self.counts.entry(token_id).or_insert((false, 0));
        entry.1 = entry.1.saturating_add(1);
    }

    /// Return `true` when penalty tracking is enabled.
    pub fn is_active(&self) -> bool {
        self.active
    }

    /// Query `(in_prompt, gen_count)` for `token_id`.
    pub fn counts_for(&self, token_id: u32) -> (bool, u32) {
        self.counts.get(&token_id).copied().unwrap_or((false, 0))
    }
}

/// Apply repetition, frequency, and presence penalties to `logits` in place (deterministic & NaN-safe).
///
/// Evaluation order before temperature scaling and `top_p`:
/// 1. Non-finite entries (`NaN`, `+Inf`, `-Inf`) are skipped untouched.
/// 2. If `repetition_penalty != 1.0` and `(in_prompt || gen_count > 0)`:
///    positive logits divide by `repetition_penalty`; non-positive logits multiply by it.
/// 3. If `gen_count > 0`: subtract `frequency_penalty * gen_count + presence_penalty`.
/// 4. Evaluate in `f64` and clamp finite outputs to `[-f32::MAX, f32::MAX]`.
pub fn apply_penalties_in_place(
    logits: &mut [f32],
    tracker: &PenaltyTracker,
    sampling: &SamplingParams,
) {
    if !sampling.has_penalties() || !tracker.active || tracker.counts.is_empty() {
        return;
    }
    let use_rep = sampling.repetition_penalty != 1.0;
    let rep = f64::from(sampling.repetition_penalty);
    let pres = f64::from(sampling.presence_penalty);
    let freq = f64::from(sampling.frequency_penalty);
    let f32_lim = f64::from(f32::MAX);

    for (&tok, &(in_prompt, gen_count)) in &tracker.counts {
        let idx = tok as usize;
        if idx >= logits.len() {
            continue;
        }
        let raw = logits[idx];
        if !raw.is_finite() {
            continue;
        }
        let mut x = f64::from(raw);
        if use_rep && (in_prompt || gen_count > 0) {
            x = if x > 0.0 { x / rep } else { x * rep };
        }
        if gen_count > 0 {
            x -= freq * f64::from(gen_count) + pres;
        }
        logits[idx] = x.clamp(-f32_lim, f32_lim) as f32;
    }
}

/// Apply the `top_k` and `min_p` filters of `sampling` to `logits` in place by setting excluded
/// entries to `-inf` (no-op at greedy temperature or when both filters are disabled).
///
/// `min_p` keeps token `i` iff `p_i >= min_p * p_max` at the request temperature, which is
/// `l_i >= l_max + T * ln(min_p)` in logit space. `top_k` keeps the `k` largest finite logits
/// (ties at the boundary are kept, so at least `k` tokens survive). The argmax always survives.
pub fn apply_logit_filters_in_place(logits: &mut [f32], sampling: &SamplingParams) {
    if !sampling.has_logit_filters() {
        return;
    }
    let finite_max = logits
        .iter()
        .copied()
        .filter(|x| x.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    if !finite_max.is_finite() {
        return;
    }
    if sampling.min_p > 0.0 {
        let floor = f64::from(finite_max)
            + f64::from(sampling.temperature) * f64::from(sampling.min_p).ln();
        for x in logits.iter_mut() {
            if x.is_finite() && f64::from(*x) < floor {
                *x = f32::NEG_INFINITY;
            }
        }
    }
    if sampling.top_k > 0 {
        let mut finite: Vec<f32> = logits.iter().copied().filter(|x| x.is_finite()).collect();
        if finite.len() > sampling.top_k {
            let k = sampling.top_k - 1;
            finite.select_nth_unstable_by(k, |a, b| b.total_cmp(a));
            let kth = finite[k];
            for x in logits.iter_mut() {
                if x.is_finite() && *x < kth {
                    *x = f32::NEG_INFINITY;
                }
            }
        }
    }
}

/// Compute exact FP64 stabilized `log_softmax` (`T = 1.0`) for `chosen_token` and up to `top_k`
/// highest-probability tokens (descending by log-probability, ascending by token ID on ties).
///
/// Non-finite logits (`NaN`, `+-Inf`) are excluded from the normalization sum and `top_logprobs`.
pub fn compute_token_logprob(
    logits: &[f32],
    chosen_token: u32,
    top_k: usize,
) -> Result<TokenLogprob> {
    if logits.is_empty() {
        return Err(RuntimeError::Runtime(
            "compute_token_logprob received empty logits slice".into(),
        ));
    }
    let chosen_idx = chosen_token as usize;
    if chosen_idx >= logits.len() {
        return Err(RuntimeError::Runtime(format!(
            "chosen_token {chosen_token} >= logits len {}",
            logits.len()
        )));
    }

    let mut max_logit = f64::NEG_INFINITY;
    for &x in logits {
        if x.is_finite() {
            let xf = f64::from(x);
            if xf > max_logit {
                max_logit = xf;
            }
        }
    }
    if !max_logit.is_finite() {
        return Err(RuntimeError::Runtime(
            "compute_token_logprob received all-nonfinite logits row".into(),
        ));
    }

    let k = top_k.min(MAX_TOP_LOGPROBS);
    let mut top: Vec<(f32, u32)> = Vec::with_capacity(k);
    let mut sum_exp = 0.0f64;

    for (idx, &x) in logits.iter().enumerate() {
        if !x.is_finite() {
            continue;
        }
        sum_exp += (f64::from(x) - max_logit).exp();
        if k == 0 {
            continue;
        }
        if top.len() < k || x > top[top.len() - 1].0 {
            let id = idx as u32;
            let pos = top.partition_point(|&(val, tid)| val > x || (val == x && tid < id));
            if top.len() == k {
                top.pop();
            }
            top.insert(pos, (x, id));
        }
    }

    if !sum_exp.is_finite() || sum_exp <= 0.0 {
        return Err(RuntimeError::Runtime(
            "compute_token_logprob produced non-positive normalization sum".into(),
        ));
    }

    let chosen_raw = logits[chosen_idx];
    if !chosen_raw.is_finite() {
        return Err(RuntimeError::Runtime(format!(
            "chosen_token {chosen_token} has non-finite logit {chosen_raw}"
        )));
    }
    let log_sum_exp = sum_exp.ln();
    let to_finite_lp = |raw: f32| -> f32 {
        ((f64::from(raw) - max_logit) - log_sum_exp).clamp(f64::from(-f32::MAX), 0.0) as f32
    };
    let logprob = to_finite_lp(chosen_raw);
    let top_logprobs = top
        .into_iter()
        .map(|(val, id)| (id, to_finite_lp(val)))
        .collect();

    Ok(TokenLogprob {
        token_id: chosen_token,
        logprob,
        top_logprobs,
    })
}

#[cfg(test)]
mod logit_filter_tests {
    use super::*;

    fn params(t: f32, top_k: usize, min_p: f32) -> SamplingParams {
        SamplingParams {
            temperature: t,
            top_k,
            min_p,
            ..SamplingParams::default()
        }
    }

    #[test]
    fn top_k_keeps_the_k_largest() {
        let mut l = vec![1.0, 5.0, 3.0, 4.0, f32::NEG_INFINITY, 2.0];
        apply_logit_filters_in_place(&mut l, &params(1.0, 2, 0.0));
        let kept: Vec<usize> = (0..l.len()).filter(|&i| l[i].is_finite()).collect();
        assert_eq!(kept, vec![1, 3]);
    }

    #[test]
    fn min_p_is_relative_to_the_max_probability() {
        // p_i / p_max = exp((l_i - l_max) / T); min_p = 0.5 keeps l_i >= l_max - T ln 2.
        let mut l = vec![0.0, -0.5, -0.8, -2.0];
        apply_logit_filters_in_place(&mut l, &params(1.0, 0, 0.5));
        assert!(l[0].is_finite() && l[1].is_finite());
        assert!(!l[2].is_finite() && !l[3].is_finite());
        // Higher temperature flattens the distribution, so -0.8 survives at T = 2.
        let mut l = vec![0.0, -0.5, -0.8, -2.0];
        apply_logit_filters_in_place(&mut l, &params(2.0, 0, 0.5));
        assert!(l[2].is_finite() && !l[3].is_finite());
    }

    #[test]
    fn greedy_or_disabled_filters_are_noops() {
        let orig = vec![1.0, 2.0, 3.0];
        for p in [
            params(0.0, 1, 0.9),
            params(1.0, 0, 0.0),
            params(1.0, 10, 0.0),
        ] {
            let mut l = orig.clone();
            apply_logit_filters_in_place(&mut l, &p);
            assert_eq!(l, orig);
        }
    }
}
