//! Prompt Lookup Drafter (`PLD`) with legacy 3-gram mode and optional SOTA guards: an online
//! suffix automaton index, the `crosses_line` rule, and [`CopyBackoff`].
//!
//! The SOTA index returns the longest suffix match (exact unless a query exhausts its bounded
//! suffix-link hop budget, in which case it drafts nothing) at an approximately most recent
//! occurrence: exact when the matched state lies within 8 suffix-link ancestors of each newer
//! occurrence, otherwise an older valid one (see `sam.rs`).
//!
//! Unlike the previous 4-gram index, whose suffix scan stopped at 64 tokens, [`PldMatch::suffix`]
//! and [`PldMatch::crosses_line`] cover the full matched span. With `min_suffix_unconditional <=
//! 64` (every shipped configuration uses 32) guard verdicts for spans longer than 64 are
//! unchanged, because such spans qualify as long either way. With a larger threshold, a long
//! span whose only newline lies beyond 64 tokens now qualifies through `crosses_line`, and spans
//! longer than 64 can reach the unconditional threshold; both are intended.

use super::sam::SuffixAutomaton;
pub use super::CopyBackoff;

/// Guards that reject low-value prompt-lookup matches.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PldGuardConfig {
    /// Token ids that end a line.
    pub newline_tokens: Vec<u32>,
    /// Minimum suffix length for matches that cross a line.
    pub min_suffix_cross_line: usize,
    /// Suffix length accepted unconditionally.
    pub min_suffix_unconditional: usize,
}

impl PldGuardConfig {
    /// Build guards (newline tokens are sorted and de-duplicated).
    pub fn new(mut newline_tokens: Vec<u32>, min_cross: usize, min_uncond: usize) -> Self {
        newline_tokens.sort_unstable();
        newline_tokens.dedup();
        let min_suffix_cross_line = min_cross.max(4);
        Self {
            newline_tokens,
            min_suffix_cross_line,
            min_suffix_unconditional: min_uncond.max(min_suffix_cross_line),
        }
    }
    /// Whether `tok` ends a line.
    #[inline]
    pub fn is_newline(&self, tok: u32) -> bool {
        self.newline_tokens.binary_search(&tok).is_ok()
    }
}

/// One prompt-lookup match.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PldMatch {
    /// Drafted continuation tokens.
    pub draft: Vec<u32>,
    /// Matched suffix length over the full span (not capped).
    pub suffix: usize,
    /// Whether a newline lies inside the matched span, its final token excluded.
    pub crosses_line: bool,
}

#[derive(Clone, Debug)]
struct SotaIndex {
    cfg: PldGuardConfig,
    /// `newlines[k]` = number of newline tokens in `history[..k]`.
    newlines: Vec<u32>,
    sam: SuffixAutomaton,
    backoff: CopyBackoff,
}

impl SotaIndex {
    /// Shortest suffix a match may report (the guards require at least this).
    const MIN_SUFFIX: usize = 4;

    fn new(cfg: PldGuardConfig) -> Self {
        let mut newlines = Vec::with_capacity(4096);
        newlines.push(0);
        Self {
            cfg,
            newlines,
            sam: SuffixAutomaton::new(Self::MIN_SUFFIX, SuffixAutomaton::RECENCY_DEPTH),
            backoff: CopyBackoff::new(),
        }
    }
    fn reset(&mut self) {
        self.newlines.truncate(1);
        self.sam.reset();
        self.backoff.reset();
    }
    fn reserve(&mut self, extra: usize) {
        self.newlines.reserve(extra);
        self.sam.reserve(extra);
    }
    fn push(&mut self, tok: u32) {
        let seen = self.newlines.last().copied().unwrap_or(0);
        self.newlines
            .push(seen.saturating_add(u32::from(self.cfg.is_newline(tok))));
        self.sam.push(tok);
    }
    fn match_best(&self, hist: &[u32], ext: &[u32], max_extra: usize) -> Option<PldMatch> {
        debug_assert_eq!(hist.len(), self.sam.len());
        if hist.len() + ext.len() < Self::MIN_SUFFIX || max_extra == 0 {
            return None;
        }
        let hit = self.sam.longest_match(ext)?;
        let start = hit.end + 1;
        let draft = hist[start..start.saturating_add(max_extra).min(hist.len())].to_vec();
        // A newline strictly inside the matched span (its final token excluded).
        let crosses_line = self.newlines[hit.end] > self.newlines[hit.end + 1 - hit.suffix];
        (!draft.is_empty()).then_some(PldMatch {
            draft,
            suffix: hit.suffix,
            crosses_line,
        })
    }
    fn qualifies(&self, m: &PldMatch) -> (bool, bool) {
        let is_long = m.suffix >= self.cfg.min_suffix_unconditional;
        let ok = is_long || (m.suffix >= self.cfg.min_suffix_cross_line && m.crosses_line);
        (ok, is_long)
    }
}

/// Hash-indexed prompt-lookup drafter over the token history.
#[derive(Clone, Debug)]
pub struct PromptLookupDrafter {
    history: Vec<u32>,
    ht: Vec<[u32; 4]>,
    hcur: Vec<u32>,
    copy_offset: usize,
    n_min: usize,
    sota: Option<SotaIndex>,
}

impl PromptLookupDrafter {
    const BUCKETS: usize = 65_536;
    const RECENCY_WINDOW: usize = 4_096;
    const MAX_MATCH: usize = 8;

    /// Drafter with minimum n-gram length `n_min`.
    pub fn new(n_min: usize) -> Self {
        Self {
            history: Vec::with_capacity(4096),
            ht: vec![[0u32; 4]; Self::BUCKETS],
            hcur: vec![0u32; Self::BUCKETS],
            copy_offset: 0,
            n_min: n_min.max(3),
            sota: None,
        }
    }
    /// Drafter with SOTA guards and copy backoff.
    pub fn with_sota_guards(
        mut self,
        newline_tokens: &[u32],
        min_suffix_cross_line: usize,
        min_suffix_unconditional: usize,
    ) -> Self {
        let cfg = PldGuardConfig::new(
            newline_tokens.to_vec(),
            min_suffix_cross_line,
            min_suffix_unconditional,
        );
        let mut idx = SotaIndex::new(cfg);
        idx.reserve(self.history.len());
        for &tok in &self.history {
            idx.push(tok);
        }
        self.sota = Some(idx);
        self
    }
    /// Whether SOTA guards are enabled.
    pub fn has_sota_guards(&self) -> bool {
        self.sota.is_some()
    }
    /// Heap bytes held by the SOTA index (excludes the shared history).
    #[cfg(test)]
    pub(crate) fn sota_heap_bytes(&self) -> usize {
        self.sota
            .as_ref()
            .map_or(0, |s| s.newlines.capacity() * 4 + s.sam.heap_bytes())
    }
    /// Token history (test-only, for same-basis A/B references).
    #[cfg(test)]
    pub(crate) fn history(&self) -> &[u32] {
        &self.history
    }
    /// SOTA match plus suffix-link hops taken (test-only instrumentation).
    #[cfg(test)]
    pub(crate) fn sota_match_hops(&self, ext: &[u32]) -> Option<(bool, usize)> {
        let (hit, hops) = self.sota.as_ref()?.sam.longest_match_hops(ext);
        Some((hit.is_some(), hops))
    }
    /// SOTA match suffix length with an explicit hop budget (test-only instrumentation).
    #[cfg(test)]
    pub(crate) fn sota_match_suffix_budget(&self, ext: &[u32], max_hops: usize) -> (usize, usize) {
        let (hit, hops) = self
            .sota
            .as_ref()
            .map_or((None, 0), |s| s.sam.longest_match_budget(ext, max_hops));
        (hit.map_or(0, |h| h.suffix), hops)
    }
    /// `(states, transitions, table slots)` of the SOTA suffix automaton.
    #[cfg(test)]
    pub(crate) fn sota_counts(&self) -> (usize, usize, usize) {
        self.sota.as_ref().map_or((0, 0, 0), |s| s.sam.counts())
    }
    /// Copy backoff state when SOTA guards are enabled.
    pub fn copy_backoff(&self) -> Option<&CopyBackoff> {
        self.sota.as_ref().map(|s| &s.backoff)
    }
    /// Clear history and indexes.
    pub fn reset(&mut self) {
        self.history.clear();
        self.ht.fill([0u32; 4]);
        self.hcur.fill(0);
        self.copy_offset = 0;
        if let Some(s) = &mut self.sota {
            s.reset();
        }
    }
    /// Append tokens to the history and index them.
    pub fn observe(&mut self, tokens: &[u32]) {
        self.history.reserve(tokens.len());
        if let Some(s) = &mut self.sota {
            s.reserve(tokens.len());
        }
        for &tok in tokens {
            let p = self.history.len();
            self.history.push(tok);
            if let Some(s) = &mut self.sota {
                s.push(tok);
            }
            if p >= 2 {
                let b = Self::hash3(self.history[p - 2], self.history[p - 1], tok);
                self.ht[b][(self.hcur[b] as usize) & 3] = (p + 1) as u32;
                self.hcur[b] = self.hcur[b].wrapping_add(1);
            }
        }
    }
    /// Observe prompt-lookup acceptance.
    pub fn observe_pld_outcome(&mut self, drafted: usize, accepted: usize) {
        if let Some(s) = &mut self.sota {
            s.backoff.observe_outcome(drafted, accepted);
        }
    }
    /// Observe a copy round for backoff.
    pub fn observe_copy_round(
        &mut self,
        drafted: usize,
        accepted: usize,
        elapsed_ms: f64,
        narrow: usize,
    ) {
        if let Some(s) = &mut self.sota {
            s.backoff
                .observe_copy(drafted, accepted, elapsed_ms, narrow);
        }
    }
    /// Observe a staged round for backoff.
    pub fn observe_stage_round(&mut self, tokens: usize, elapsed_ms: f64) {
        if let Some(s) = &mut self.sota {
            s.backoff.observe_stage(tokens, elapsed_ms);
        }
    }
    /// Best guarded match for `prefix`.
    pub fn match_best_sota(&self, prefix: &[u32], max_extra: usize) -> Option<PldMatch> {
        if prefix.is_empty() || max_extra == 0 {
            return None;
        }
        self.sota
            .as_ref()?
            .match_best(&self.history, &prefix[1..], max_extra)
    }
    /// Guarded deterministic extension of `prefix`.
    pub fn extend_guarded_deterministic(&self, prefix: &[u32], max_extra: usize) -> Vec<u32> {
        let Some(s) = &self.sota else {
            return Vec::new();
        };
        self.match_best_sota(prefix, max_extra)
            .filter(|m| s.qualifies(m).0)
            .map_or_else(Vec::new, |m| m.draft)
    }
    /// Extend `prefix` by up to `max_extra` drafted tokens.
    pub fn extend(&mut self, prefix: &[u32], max_extra: usize) -> Vec<u32> {
        if let Some(s) = &mut self.sota {
            if max_extra == 0 || prefix.is_empty() {
                return Vec::new();
            }
            let Some(m) = s.match_best(&self.history, &prefix[1..], max_extra) else {
                return Vec::new();
            };
            let (ok, is_long) = s.qualifies(&m);
            if !ok {
                return Vec::new();
            }
            if is_long {
                s.backoff.reset_on_long_match();
            } else if !s.backoff.take() {
                return Vec::new();
            }
            return m.draft;
        }
        self.extend_legacy(prefix, max_extra)
    }
    fn extend_legacy(&mut self, prefix: &[u32], max_extra: usize) -> Vec<u32> {
        let pos = self.history.len();
        if max_extra == 0 || pos < self.n_min || prefix.is_empty() {
            self.copy_offset = 0;
            return Vec::new();
        }
        let ext = &prefix[1..];
        let total = pos + ext.len();
        let mut tail = [0xFFFF_FFFEu32; Self::MAX_MATCH];
        for (i, slot) in tail.iter_mut().enumerate() {
            if let Some(vp) = total.checked_sub(Self::MAX_MATCH - i) {
                *slot = if vp < pos {
                    self.history[vp]
                } else {
                    ext[vp - pos]
                };
            }
        }
        let (t5, t6, t7, mut best) = (tail[5], tail[6], tail[7], 0u64);
        let check = |pe: usize, best: &mut u64| {
            if pe >= 2
                && pe < pos
                && self.history[pe] == t7
                && self.history[pe - 1] == t6
                && self.history[pe - 2] == t5
            {
                let mut ml = 3usize;
                while ml < Self::MAX_MATCH.min(pe + 1)
                    && self.history[pe - ml] == tail[Self::MAX_MATCH - 1 - ml]
                {
                    ml += 1;
                }
                if ml >= self.n_min && pe + 1 < pos {
                    *best = (*best).max(((ml as u64) << 32) | ((pe + 1) as u64));
                }
            }
        };
        for pe in pos.saturating_sub(Self::RECENCY_WINDOW).max(2)..pos {
            check(pe, &mut best);
        }
        for &e in &self.ht[Self::hash3(t5, t6, t7)] {
            if e >= 3 && (e as usize) <= pos {
                check((e - 1) as usize, &mut best);
            }
        }
        if best != 0 {
            let cs = (best & 0xFFFF_FFFF) as usize;
            let avail = pos.saturating_sub(cs).min(max_extra);
            if avail > 0 {
                self.copy_offset = total.saturating_sub(cs);
                return self.history[cs..cs + avail].to_vec();
            }
        }
        let bd = self.copy_offset;
        if bd > 0 && bd < pos && self.history[pos - 1] == self.history[pos - 1 - bd] && total >= bd
        {
            let src0 = total - bd;
            let avail = pos.saturating_sub(src0).min(max_extra);
            if avail > 0 {
                return self.history[src0..src0 + avail].to_vec();
            }
        }
        self.copy_offset = 0;
        Vec::new()
    }
    #[inline]
    fn hash3(a: u32, b: u32, c: u32) -> usize {
        let mut h = a.wrapping_mul(2_654_435_761u32) ^ b.wrapping_mul(2_246_822_519u32);
        h = (h ^ (h >> 13)).wrapping_mul(3_266_489_917u32) ^ c.wrapping_mul(668_265_263u32);
        ((h ^ (h >> 16)) & 0xFFFF) as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pld_matches_suffix_and_copy_chain() {
        let mut pld = PromptLookupDrafter::new(3);
        pld.observe(&[10, 20, 30, 40, 50, 60, 70, 80, 99, 10, 20, 30]);
        assert_eq!(pld.extend(&[30], 3), vec![40, 50, 60]);
    }
}
