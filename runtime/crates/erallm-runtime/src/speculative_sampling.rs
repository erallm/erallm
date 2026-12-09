//! Pure-safe-Rust exact speculative rejection sampling (Leviathan et al. / Chen et al.)
//! matching [`crate::sampler`] target distributions (`temperature`, nucleus `top_p`,
//! non-finite safety, lowest-token-ID deterministic tie-breaking, `SplitMix64` RNG).
//!
//! # Mathematical Exactness
//!
//! Given a prefix-measurable proposal distribution `q` (from which draft token `d` was drawn)
//! and target distribution `p`:
//! - Accept `d` with probability `alpha(d) = min(1, p(d) / q(d))`.
//! - On rejection, sample from residual `p'(x) = max(0, p(x) - q(x)) / Z`, where
//!   `Z = sum_x max(0, p(x) - q(x)) = 1 - sum_y min(p(y), q(y))`.
//! - Total emission probability is `min(p(x), q(x)) + max(0, p(x) - q(x)) = p(x)` for every `x`.
//!
//! For any deterministic drafter (Prompt Lookup Decoding or top-1 argmax MTP), the true proposal
//! distribution is the point mass [`DraftProposal::PointMass`] (`q(d) = 1.0`, `q(x) = 0` for
//! `x != d`). Acceptance probability is `p(d)` and residual is `p(x) / (1 - p(d))` for `x != d`,
//! yielding **zero approximation error**. Never substitute an approximate scalar confidence
//! `p_hat < 1` for `q(d)` without the true full-vocabulary proposal distribution `q`.

use crate::error::{Result, RuntimeError};
use crate::sampler::{compute_target_distribution, sample_logits, SplitMix64, TargetDistribution};

/// Tolerance for validating that a caller-supplied full-vocab proposal distribution sums to `1.0`.
const PROPOSAL_SUM_TOL: f64 = 1e-4;

/// Draft proposal at one speculative verification position.
#[derive(Clone, Copy, Debug)]
pub enum DraftProposal<'a> {
    /// Deterministic single-token proposal (`q(token) = 1.0`, `q(x) = 0.0` for `x != token`).
    ///
    /// Exact for any prefix-measurable deterministic drafter (PLD or top-1 argmax MTP).
    PointMass {
        /// Proposed draft token ID.
        token: u32,
    },
    /// General full-vocabulary proposal distribution `q(x)` from which `token` was drawn.
    ///
    /// `probs` must have length `vocab_size`, finite non-negative entries summing to `1.0`
    /// (within `1e-4`), and strictly positive mass at `probs[token]`.
    Distribution {
        /// Draft token ID drawn from `probs`.
        token: u32,
        /// Full-vocabulary proposal probability vector `q(x)`.
        probs: &'a [f64],
    },
}

impl DraftProposal<'_> {
    /// Proposed draft token ID.
    #[inline]
    pub const fn token(&self) -> u32 {
        match *self {
            Self::PointMass { token } | Self::Distribution { token, .. } => token,
        }
    }
}

/// Verified token batch produced by [`speculative_rejection_sample`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpecSampleOutcome {
    /// Emitted tokens (`len == accepted_drafts + 1`, in `1..=k + 1`):
    /// the accepted draft prefix followed by either one residual correction token
    /// (on first rejection) or one bonus token sampled from target row `k` (if all accepted).
    pub tokens: Vec<u32>,
    /// Number of draft tokens accepted (`0..=k`).
    pub accepted_drafts: usize,
}

fn validate_sampling_params(temperature: f32, top_p: f32) -> Result<()> {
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
    Ok(())
}

fn validate_vocab_len(len: usize) -> Result<()> {
    if len == 0 {
        return Err(RuntimeError::Runtime(
            "target_probs received empty logits slice".into(),
        ));
    }
    u32::try_from(len - 1)
        .map(|_| ())
        .map_err(|_| RuntimeError::Runtime(format!("vocab size {len} exceeds u32::MAX + 1")))
}

/// Compute exact target probability distribution `p(x)` into reusable buffer `out`,
/// sharing `compute_target_distribution` with [`sample_logits`] so normalization and nucleus
/// boundary inclusion are bit-for-bit identical:
/// - `temperature <= 1e-6`: exact point mass `1.0` at argmax (NaN/Inf ignored, lowest ID tie).
/// - `temperature > 1e-6`: FP64 stabilized softmax (`w * (1.0 / sum_p)`) over finite logits
///   (all non-finite -> point mass at `0`), followed by exact nucleus `top_p` truncation.
pub fn target_probs_into(
    logits: &[f32],
    temperature: f32,
    top_p: f32,
    out: &mut Vec<f64>,
) -> Result<()> {
    validate_vocab_len(logits.len())?;
    let dist = compute_target_distribution(logits, temperature, top_p)?;
    match dist {
        TargetDistribution::PointMass(tok) => {
            out.clear();
            out.resize(logits.len(), 0.0f64);
            out[tok as usize] = 1.0;
        }
        TargetDistribution::Nucleus { entries, kept_sum } => {
            out.clear();
            out.resize(logits.len(), 0.0f64);
            if !kept_sum.is_finite() || kept_sum <= 0.0 {
                out[0] = 1.0;
            } else {
                let inv_kept = 1.0 / kept_sum;
                for (p, idx) in entries {
                    out[idx as usize] = p * inv_kept;
                }
            }
        }
        TargetDistribution::Full(probs) => {
            *out = probs;
        }
    }
    Ok(())
}

/// Compute exact target probability distribution `p(x)` for one FP32 logits vector.
pub fn target_probs(logits: &[f32], temperature: f32, top_p: f32) -> Result<Vec<f64>> {
    let mut probs = Vec::with_capacity(logits.len());
    target_probs_into(logits, temperature, top_p, &mut probs)?;
    Ok(probs)
}

/// Compute exact acceptance probability `min(1, p(d) / q(d))` and normalized residual distribution
/// `p'(x) = (p(x) - q(x))_+ / Z` for one proposal against `target_p`.
///
/// Returns `(accept_prob, residual_probs)` where `residual_probs` is empty iff `Z == 0`
/// (which occurs only when `accept_prob == 1.0` for all tokens in `q`'s support, i.e. `p == q`).
pub fn exact_acceptance_and_residual(
    target_p: &[f64],
    proposal: DraftProposal<'_>,
) -> Result<(f64, Vec<f64>)> {
    validate_vocab_len(target_p.len())?;
    let mut p_sum = 0.0f64;
    for &p in target_p {
        if !p.is_finite() || p < 0.0 {
            return Err(RuntimeError::InvalidInput(
                "target_p must contain only finite non-negative probabilities".into(),
            ));
        }
        p_sum += p;
    }
    if !p_sum.is_finite() || (p_sum - 1.0).abs() > PROPOSAL_SUM_TOL {
        return Err(RuntimeError::InvalidInput(format!(
            "target_p sum {p_sum} must be within {PROPOSAL_SUM_TOL} of 1.0"
        )));
    }
    let d_idx = proposal.token() as usize;
    if d_idx >= target_p.len() {
        return Err(RuntimeError::InvalidInput(format!(
            "draft token {} out of range for vocab_size {}",
            proposal.token(),
            target_p.len()
        )));
    }
    match proposal {
        DraftProposal::PointMass { .. } => {
            let p_d = (target_p[d_idx] / p_sum).clamp(0.0, 1.0);
            let mut residual = vec![0.0f64; target_p.len()];
            let mut z = 0.0f64;
            for (idx, &p) in target_p.iter().enumerate() {
                if idx != d_idx && p > 0.0 {
                    let pn = p / p_sum;
                    residual[idx] = pn;
                    z += pn;
                }
            }
            if z <= 0.0 {
                return Ok((p_d, Vec::new()));
            }
            for r in &mut residual {
                if *r > 0.0 {
                    *r /= z;
                }
            }
            Ok((p_d, residual))
        }
        DraftProposal::Distribution { probs: q, .. } => {
            let q_sum = validate_proposal_dist(q, target_p.len(), d_idx)?;
            if target_p == q {
                return Ok((1.0, Vec::new()));
            }
            let p_d = target_p[d_idx] / p_sum;
            let q_d = q[d_idx] / q_sum;
            let accept_prob = (p_d / q_d).clamp(0.0, 1.0);
            let mut residual = vec![0.0f64; target_p.len()];
            let mut z = 0.0f64;
            for ((slot, &p), &qv) in residual.iter_mut().zip(target_p.iter()).zip(q.iter()) {
                let diff = (p / p_sum) - (qv / q_sum);
                if diff > 0.0 {
                    *slot = diff;
                    z += diff;
                }
            }
            if z <= 0.0 {
                return Ok((accept_prob, Vec::new()));
            }
            for r in &mut residual {
                if *r > 0.0 {
                    *r /= z;
                }
            }
            Ok((accept_prob, residual))
        }
    }
}

fn validate_proposal_dist(q: &[f64], vocab_size: usize, d_idx: usize) -> Result<f64> {
    if q.len() != vocab_size {
        return Err(RuntimeError::InvalidInput(format!(
            "proposal distribution len {} != vocab_size {vocab_size}",
            q.len()
        )));
    }
    let mut sum = 0.0f64;
    for &v in q {
        if !v.is_finite() || v < 0.0 {
            return Err(RuntimeError::InvalidInput(
                "proposal distribution must contain only finite non-negative probabilities".into(),
            ));
        }
        sum += v;
    }
    if !sum.is_finite() || (sum - 1.0).abs() > PROPOSAL_SUM_TOL {
        return Err(RuntimeError::InvalidInput(format!(
            "proposal distribution sum {sum} must be within {PROPOSAL_SUM_TOL} of 1.0"
        )));
    }
    if q[d_idx] <= 0.0 {
        return Err(RuntimeError::InvalidInput(format!(
            "draft token {d_idx} has zero proposal probability"
        )));
    }
    Ok(sum)
}

fn sample_from_unnormalized(weights: &[f64], total: f64, rng: &mut SplitMix64) -> Result<u32> {
    if weights.is_empty() || !total.is_finite() || total <= 0.0 {
        return Err(RuntimeError::Runtime(
            "cannot sample from empty or zero-mass distribution".into(),
        ));
    }
    let target = rng.next_f64_unit() * total;
    let mut cdf = 0.0f64;
    let mut last_nonzero = 0usize;
    for (idx, &w) in weights.iter().enumerate() {
        if w > 0.0 {
            last_nonzero = idx;
            cdf += w;
            if cdf > target {
                return Ok(idx as u32);
            }
        }
    }
    Ok(last_nonzero as u32)
}

fn sample_point_mass_residual(
    target_p: &[f64],
    skip_idx: usize,
    rng: &mut SplitMix64,
) -> Result<u32> {
    let mut residual_sum = 0.0f64;
    for (idx, &p) in target_p.iter().enumerate() {
        if idx != skip_idx && p > 0.0 {
            residual_sum += p;
        }
    }
    if residual_sum <= 0.0 {
        let total: f64 = target_p.iter().copied().sum();
        return sample_from_unnormalized(target_p, total, rng);
    }
    let target = rng.next_f64_unit() * residual_sum;
    let mut cdf = 0.0f64;
    let mut last_nonzero = 0usize;
    for (idx, &p) in target_p.iter().enumerate() {
        if idx != skip_idx && p > 0.0 {
            last_nonzero = idx;
            cdf += p;
            if cdf > target {
                return Ok(idx as u32);
            }
        }
    }
    Ok(last_nonzero as u32)
}

fn rejection_sample_step(
    target_p: &[f64],
    proposal: DraftProposal<'_>,
    residual_scratch: &mut Vec<f64>,
    rng: &mut SplitMix64,
) -> Result<(u32, bool)> {
    let token = proposal.token();
    let d_idx = token as usize;
    match proposal {
        DraftProposal::PointMass { .. } => {
            let p_d = target_p[d_idx];
            if rng.next_f64_unit() < p_d {
                return Ok((token, true));
            }
            let corr = sample_point_mass_residual(target_p, d_idx, rng)?;
            Ok((corr, false))
        }
        DraftProposal::Distribution { probs: q, .. } => {
            let q_sum = validate_proposal_dist(q, target_p.len(), d_idx)?;
            if target_p == q {
                let _ = rng.next_f64_unit();
                return Ok((token, true));
            }
            let q_d = q[d_idx] / q_sum;
            let accept_prob = (target_p[d_idx] / q_d).min(1.0);
            if rng.next_f64_unit() < accept_prob {
                return Ok((token, true));
            }
            residual_scratch.clear();
            residual_scratch.resize(target_p.len(), 0.0f64);
            let mut z = 0.0f64;
            for ((slot, &p), &qv) in residual_scratch
                .iter_mut()
                .zip(target_p.iter())
                .zip(q.iter())
            {
                let diff = p - (qv / q_sum);
                if diff > 0.0 {
                    *slot = diff;
                    z += diff;
                }
            }
            let corr = if z <= 0.0 {
                let total: f64 = target_p.iter().copied().sum();
                sample_from_unnormalized(target_p, total, rng)?
            } else {
                sample_from_unnormalized(residual_scratch, z, rng)?
            };
            Ok((corr, false))
        }
    }
}

/// Run exact multi-step speculative rejection sampling for `k = proposals.len()` draft tokens
/// against `k + 1` flattened target FP32 logit rows (`target_logits.len() == (k + 1) * vocab_size`).
///
/// Target probability distributions are computed lazily per step: on early rejection at step `j`,
/// target rows `j + 1 ..= k` are never softmaxed or sorted.
pub fn speculative_rejection_sample(
    proposals: &[DraftProposal<'_>],
    target_logits: &[f32],
    vocab_size: usize,
    temperature: f32,
    top_p: f32,
    rng: &mut SplitMix64,
) -> Result<SpecSampleOutcome> {
    validate_vocab_len(vocab_size)?;
    validate_sampling_params(temperature, top_p)?;

    let k = proposals.len();
    let expected_len = (k + 1).checked_mul(vocab_size).ok_or_else(|| {
        RuntimeError::InvalidInput("speculative target logits size overflow".into())
    })?;
    if target_logits.len() != expected_len {
        return Err(RuntimeError::InvalidInput(format!(
            "target_logits len {} != (k + 1) * vocab_size ({expected_len})",
            target_logits.len()
        )));
    }
    for (i, prop) in proposals.iter().enumerate() {
        if (prop.token() as usize) >= vocab_size {
            return Err(RuntimeError::InvalidInput(format!(
                "draft token {} at position {i} exceeds vocab_size {vocab_size}",
                prop.token()
            )));
        }
        if let DraftProposal::Distribution { probs, .. } = prop {
            if probs.len() != vocab_size {
                return Err(RuntimeError::InvalidInput(format!(
                    "proposal distribution at position {i} has len {} != vocab_size {vocab_size}",
                    probs.len()
                )));
            }
        }
    }

    let mut probs_buf = Vec::with_capacity(vocab_size);
    let mut residual_buf = Vec::new();
    let mut tokens = Vec::with_capacity(k + 1);

    for (step, &prop) in proposals.iter().enumerate() {
        let row = &target_logits[step * vocab_size..(step + 1) * vocab_size];
        target_probs_into(row, temperature, top_p, &mut probs_buf)?;
        let (tok, accepted) = rejection_sample_step(&probs_buf, prop, &mut residual_buf, rng)?;
        tokens.push(tok);
        if !accepted {
            return Ok(SpecSampleOutcome {
                tokens,
                accepted_drafts: step,
            });
        }
    }

    let bonus_row = &target_logits[k * vocab_size..(k + 1) * vocab_size];
    let bonus = sample_logits(bonus_row, temperature, top_p, rng)?;
    tokens.push(bonus);
    Ok(SpecSampleOutcome {
        tokens,
        accepted_drafts: k,
    })
}

/// Convenience wrapper for deterministic drafters (PLD / top-1 argmax MTP) where every draft
/// token has an exact point-mass proposal (`q(d) = 1.0`).
pub fn speculative_rejection_sample_point_mass(
    draft_tokens: &[u32],
    target_logits: &[f32],
    vocab_size: usize,
    temperature: f32,
    top_p: f32,
    rng: &mut SplitMix64,
) -> Result<SpecSampleOutcome> {
    let proposals: Vec<DraftProposal<'_>> = draft_tokens
        .iter()
        .map(|&token| DraftProposal::PointMass { token })
        .collect();
    speculative_rejection_sample(
        &proposals,
        target_logits,
        vocab_size,
        temperature,
        top_p,
        rng,
    )
}
