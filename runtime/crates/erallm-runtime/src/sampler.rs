//! Deterministic cross-platform token sampler (`SplitMix64` + FP64 softmax + nucleus `top_p`,
//! deterministic repetition/presence/frequency penalties, and FP64 `log_softmax` logprobs).

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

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

    if top_p < 1.0 {
        let mut active: Vec<(f64, u32)> = Vec::new();
        let mut sum_p = 0.0f64;
        for (idx, &x) in logits.iter().enumerate() {
            if x.is_finite() {
                let p = (f64::from(x) * inv_t - max_scaled).exp();
                sum_p += p;
                if p > 0.0 {
                    active.push((p, idx as u32));
                }
            }
        }
        if !sum_p.is_finite() || sum_p <= 0.0 {
            return Ok(TargetDistribution::PointMass(0));
        }
        let inv_sum = 1.0 / sum_p;
        for (p, _) in &mut active {
            *p *= inv_sum;
        }
        active.retain(|&(p, _)| p > 0.0);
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

#[derive(Copy, Clone)]
struct MinF32(f32);

impl PartialEq for MinF32 {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.0.total_cmp(&other.0) == Ordering::Equal
    }
}

impl Eq for MinF32 {}

impl Ord for MinF32 {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        other.0.total_cmp(&self.0)
    }
}

impl PartialOrd for MinF32 {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Find the `k`-th largest finite logit under `f32::total_cmp` when strictly more than `k`
/// finite entries exist, using a bounded size-`k` min-heap (`k >= 1`).
fn kth_largest_finite_heap(logits: &[f32], k: usize) -> Option<f32> {
    let mut heap: BinaryHeap<MinF32> = BinaryHeap::with_capacity(k);
    let mut finite_count = 0usize;
    for &x in logits {
        if !x.is_finite() {
            continue;
        }
        finite_count += 1;
        if heap.len() < k {
            heap.push(MinF32(x));
        } else if heap.peek().is_some_and(|top| x.total_cmp(&top.0).is_gt()) {
            if let Some(mut top) = heap.peek_mut() {
                *top = MinF32(x);
            }
        }
    }
    (finite_count > k).then(|| heap.peek().expect("k >= 1 and finite_count > k").0)
}

fn kth_largest_finite(logits: &[f32], k: usize) -> Option<f32> {
    if k <= 256 && k.saturating_mul(16) < logits.len() {
        return kth_largest_finite_heap(logits, k);
    }
    let mut finite = Vec::with_capacity(logits.len());
    finite.extend(logits.iter().copied().filter(|x| x.is_finite()));
    if finite.len() > k {
        let idx = k - 1;
        finite.select_nth_unstable_by(idx, |a, b| b.total_cmp(a));
        Some(finite[idx])
    } else {
        None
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
        if let Some(kth) = kth_largest_finite(logits, sampling.top_k) {
            for x in logits.iter_mut() {
                if x.is_finite() && *x < kth {
                    *x = f32::NEG_INFINITY;
                }
            }
        }
    }
}

#[inline]
fn finite_logprob(raw: f32, max_logit: f64, log_sum_exp: f64) -> f32 {
    ((f64::from(raw) - max_logit) - log_sum_exp).clamp(f64::from(-f32::MAX), 0.0) as f32
}

/// Precomputed FP64 `log_softmax` summary (`T = 1.0`) over a pre-filter logits row so `driver.rs`
/// can report exact pre-filter [`TokenLogprob`] after in-place `top_k`/`min_p` filtering without
/// cloning the full vocabulary logits buffer.
pub(crate) struct PrecomputedLogprobStats {
    vocab_len: usize,
    max_logit: f64,
    log_sum_exp: f64,
    top_logprobs: Vec<(u32, f32)>,
}

impl PrecomputedLogprobStats {
    pub(crate) fn compute(logits: &[f32], top_k: usize) -> Result<Self> {
        if logits.is_empty() {
            return Err(RuntimeError::Runtime(
                "compute_token_logprob received empty logits slice".into(),
            ));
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

        let log_sum_exp = sum_exp.ln();
        let top_logprobs = top
            .into_iter()
            .map(|(val, id)| (id, finite_logprob(val, max_logit, log_sum_exp)))
            .collect();

        Ok(Self {
            vocab_len: logits.len(),
            max_logit,
            log_sum_exp,
            top_logprobs,
        })
    }

    pub(crate) fn finish(self, chosen_token: u32, chosen_raw: f32) -> Result<TokenLogprob> {
        let chosen_idx = chosen_token as usize;
        if chosen_idx >= self.vocab_len {
            return Err(RuntimeError::Runtime(format!(
                "chosen_token {chosen_token} >= logits len {}",
                self.vocab_len
            )));
        }
        if !chosen_raw.is_finite() {
            return Err(RuntimeError::Runtime(format!(
                "chosen_token {chosen_token} has non-finite logit {chosen_raw}"
            )));
        }
        Ok(TokenLogprob {
            token_id: chosen_token,
            logprob: finite_logprob(chosen_raw, self.max_logit, self.log_sum_exp),
            top_logprobs: self.top_logprobs,
        })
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
    PrecomputedLogprobStats::compute(logits, top_k)?.finish(chosen_token, logits[chosen_idx])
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

    fn reference_top_k_filter(logits: &mut [f32], top_k: usize) {
        let mut finite: Vec<f32> = logits.iter().copied().filter(|x| x.is_finite()).collect();
        if finite.len() > top_k {
            finite.select_nth_unstable_by(top_k - 1, |a, b| b.total_cmp(a));
            let kth = finite[top_k - 1];
            for x in logits.iter_mut() {
                if x.is_finite() && *x < kth {
                    *x = f32::NEG_INFINITY;
                }
            }
        }
    }

    #[test]
    fn top_k_heap_matches_select_nth_bit_for_bit_including_signed_zero_ties_nan() {
        let edge_cases: Vec<Vec<f32>> = vec![
            vec![0.0, -0.0, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY],
            vec![-0.0, 0.0, 0.0, -0.0, -0.5, 1.0, 1.0],
            vec![f32::NAN, f32::NEG_INFINITY, 3.5],
            (0..2048)
                .map(|i| {
                    if i % 97 == 0 {
                        f32::NAN
                    } else if i % 83 == 0 {
                        f32::NEG_INFINITY
                    } else {
                        ((i * 37) % 113) as f32 * 0.25 - 10.0
                    }
                })
                .collect(),
        ];
        for logits in &edge_cases {
            for k in [1usize, 2, 5, 20, 64, 300] {
                let mut ref_out = logits.clone();
                reference_top_k_filter(&mut ref_out, k);
                let mut fast_out = logits.clone();
                apply_logit_filters_in_place(&mut fast_out, &params(1.0, k, 0.0));
                assert_eq!(fast_out.len(), ref_out.len());
                for (a, b) in fast_out.iter().zip(ref_out.iter()) {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "mismatch for len={} k={k}",
                        logits.len()
                    );
                }
                // Directly compare heap selector against select_nth on small edge cases too.
                let mut finite: Vec<f32> =
                    logits.iter().copied().filter(|x| x.is_finite()).collect();
                let ref_kth = (finite.len() > k).then(|| {
                    finite.select_nth_unstable_by(k - 1, |a, b| b.total_cmp(a));
                    finite[k - 1]
                });
                let heap_kth = kth_largest_finite_heap(logits, k);
                assert_eq!(
                    heap_kth.map(f32::to_bits),
                    ref_kth.map(f32::to_bits),
                    "heap kth mismatch for len={} k={k}",
                    logits.len()
                );
            }
        }
    }

    #[test]
    fn nucleus_target_distribution_matches_full_probs_reference_bit_for_bit() {
        let mut logits = vec![f32::NEG_INFINITY; 4096];
        for (idx, val) in [
            (7usize, 10.0f32),
            (13, 10.0),
            (42, 9.25),
            (99, 8.0),
            (512, -1000.0), // underflows exp() to 0.0
            (1024, 9.25),
            (2048, f32::NAN),
            (3000, -700.0),
        ] {
            logits[idx] = val;
        }
        let temp = 0.8f32;
        let top_p = 0.95f32;

        // Reference implementation matching the original full-vocab `probs` buffer.
        let inv_t = 1.0f64 / f64::from(temp);
        let max_scaled = logits
            .iter()
            .filter(|x| x.is_finite())
            .map(|&x| f64::from(x) * inv_t)
            .fold(f64::NEG_INFINITY, f64::max);
        let mut probs = vec![0.0f64; logits.len()];
        let mut sum_p = 0.0f64;
        for (slot, &x) in probs.iter_mut().zip(logits.iter()) {
            if x.is_finite() {
                let p = (f64::from(x) * inv_t - max_scaled).exp();
                *slot = p;
                sum_p += p;
            }
        }
        let inv_sum = 1.0 / sum_p;
        for p in &mut probs {
            *p *= inv_sum;
        }
        let mut ref_active: Vec<(f64, u32)> = probs
            .iter()
            .enumerate()
            .filter_map(|(i, &p)| (p > 0.0).then_some((p, i as u32)))
            .collect();
        ref_active.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut ref_kept_sum = 0.0f64;
        let mut keep_cnt = 0usize;
        for (k, &(p, _)) in ref_active.iter().enumerate() {
            if k > 0 && ref_kept_sum >= f64::from(top_p) {
                break;
            }
            ref_kept_sum += p;
            keep_cnt = k + 1;
        }
        ref_active.truncate(keep_cnt);

        let got = compute_target_distribution(&logits, temp, top_p).unwrap();
        let TargetDistribution::Nucleus { entries, kept_sum } = got else {
            panic!("expected Nucleus distribution");
        };
        assert_eq!(kept_sum.to_bits(), ref_kept_sum.to_bits());
        assert_eq!(entries.len(), ref_active.len());
        for ((gp, gi), (rp, ri)) in entries.iter().zip(ref_active.iter()) {
            assert_eq!(gi, ri);
            assert_eq!(gp.to_bits(), rp.to_bits());
        }
    }
}
