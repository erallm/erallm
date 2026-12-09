//! Test-only reference: the pre-SAM 4-gram hash-chain index (newest 8 candidates, suffix scan
//! capped at 64) wrapped in the same guard + [`CopyBackoff`] policy as
//! [`super::PromptLookupDrafter::extend`]. Used only by A/B replay benchmarks.
//!
//! It embeds a legacy [`PromptLookupDrafter`] so `observe()` pays the same shared costs (token
//! history + 3-gram ring) as the shipped SOTA drafter; only the index differs.

use std::collections::HashMap;

use super::{CopyBackoff, PldGuardConfig, PldMatch, PromptLookupDrafter};

#[derive(Clone, Debug)]
pub(crate) struct NgramRefDrafter {
    cfg: PldGuardConfig,
    legacy: PromptLookupDrafter,
    breaks: Vec<bool>,
    head: HashMap<[u32; 4], u32>,
    prev: Vec<u32>,
    backoff: CopyBackoff,
}

impl NgramRefDrafter {
    const NONE: u32 = u32::MAX;
    const SUFFIX_CAP: usize = 64;
    const CANDIDATES: usize = 8;

    pub fn new(newline_tokens: &[u32], min_cross: usize, min_uncond: usize) -> Self {
        Self {
            cfg: PldGuardConfig::new(newline_tokens.to_vec(), min_cross, min_uncond),
            legacy: PromptLookupDrafter::new(3),
            breaks: Vec::with_capacity(4096),
            head: HashMap::new(),
            prev: Vec::with_capacity(4096),
            backoff: CopyBackoff::new(),
        }
    }
    pub fn reset(&mut self) {
        self.legacy.reset();
        self.breaks.clear();
        self.head.clear();
        self.prev.clear();
        self.backoff.reset();
    }
    pub fn heap_bytes(&self) -> usize {
        // Index only (history excluded); hashbrown: key + value + 1 control byte per bucket.
        self.breaks.capacity() + self.prev.capacity() * 4 + self.head.capacity() * (16 + 4 + 1)
    }
    pub fn observe(&mut self, tokens: &[u32]) {
        self.legacy.observe(tokens);
        let h = self.legacy.history();
        let start = h.len() - tokens.len();
        for n in start + 1..=h.len() {
            let tok = h[n - 1];
            self.breaks.push(self.cfg.is_newline(tok));
            self.prev.push(Self::NONE);
            if n > 4 {
                let key = [h[n - 5], h[n - 4], h[n - 3], h[n - 2]];
                if let Some(old) = self.head.insert(key, (n - 1) as u32) {
                    self.prev[n - 1] = old;
                }
            }
        }
    }
    pub fn observe_pld_outcome(&mut self, drafted: usize, accepted: usize) {
        self.backoff.observe_outcome(drafted, accepted);
    }
    pub fn match_best(&self, ext: &[u32], max_extra: usize) -> Option<PldMatch> {
        let hist = self.legacy.history();
        let total = hist.len() + ext.len();
        if total < 4 || max_extra == 0 {
            return None;
        }
        let at = |i: usize| {
            if i < hist.len() {
                hist[i]
            } else {
                ext[i - hist.len()]
            }
        };
        let gram = [at(total - 4), at(total - 3), at(total - 2), at(total - 1)];
        let mut p = (*self.head.get(&gram)?) as usize;
        let scan = |pos: usize| {
            let (mut suf, mut cross, mut a, mut b) = (0usize, false, pos, total);
            while suf < Self::SUFFIX_CAP && a > 0 && b > 0 {
                a -= 1;
                b -= 1;
                if hist[a] != at(b) {
                    break;
                }
                cross |= suf > 0 && self.breaks[a];
                suf += 1;
            }
            PldMatch {
                draft: hist[pos..pos.saturating_add(max_extra).min(hist.len())].to_vec(),
                suffix: suf,
                crosses_line: cross,
            }
        };
        let mut best = scan(p);
        for _ in 1..Self::CANDIDATES {
            let np = self.prev[p];
            if best.suffix >= Self::SUFFIX_CAP || np == Self::NONE {
                break;
            }
            p = np as usize;
            let cand = scan(p);
            if cand.suffix > best.suffix {
                best = cand;
            }
        }
        (!best.draft.is_empty()).then_some(best)
    }
    /// Same policy as `PromptLookupDrafter::extend` with SOTA guards.
    pub fn extend(&mut self, prefix: &[u32], max_extra: usize) -> Vec<u32> {
        if max_extra == 0 || prefix.is_empty() {
            return Vec::new();
        }
        let Some(m) = self.match_best(&prefix[1..], max_extra) else {
            return Vec::new();
        };
        let is_long = m.suffix >= self.cfg.min_suffix_unconditional;
        let ok = is_long || (m.suffix >= self.cfg.min_suffix_cross_line && m.crosses_line);
        if !ok {
            return Vec::new();
        }
        if is_long {
            self.backoff.reset_on_long_match();
        } else if !self.backoff.take() {
            return Vec::new();
        }
        m.draft
    }
}
