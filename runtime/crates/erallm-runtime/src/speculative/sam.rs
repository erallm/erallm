//! Online suffix automaton over the token history (SAM Decoding, arXiv:2411.10666).
//!
//! [`SuffixAutomaton`] finds the longest suffix of `history ++ ext` that also occurs earlier in
//! the history with at least one continuation token.
//!
//! - Length: exact, unless a query exhausts its suffix-link hop budget
//!   ([`SuffixAutomaton::MAX_LINK_HOPS`]); it then returns `None` (no draft, never a wrong one).
//!   This bounds every query at `O(ext.len() + MAX_LINK_HOPS)` even on periodic histories such as `a^N`,
//!   where an unbounded walk would cost `O(N)` per query.
//! - Occurrence: approximately the most recent. Each appended position updates its state and at
//!   most [`SuffixAutomaton::RECENCY_DEPTH`] suffix-link ancestors, so the returned occurrence is
//!   exact for states within that depth and otherwise an older but valid occurrence.
//! - Cost: construction is `O(1)` amortized per token. Transitions live in one flat
//!   open-addressing table keyed by `(state, token)` with a per-instance random multiplier, so no
//!   per-state map is allocated and chosen token IDs cannot target probe collisions.
//! - Capacity: indexing stops after [`SuffixAutomaton::MAX_TOKENS`] tokens so state and edge IDs
//!   never reach the `u32::MAX` sentinel; queries then return `None`.

const NONE: u32 = u32::MAX;
const ROOT: u32 = 0;
const EMPTY: u64 = u64::MAX;

#[derive(Clone, Copy, Debug)]
struct State {
    len: u32,
    link: u32,
    /// Most recent known end position of this state's strings.
    last_end: u32,
    /// The known end position before `last_end`, or `NONE`.
    prev_end: u32,
    /// Head of this state's edge chain in `EdgeTable::chain` (for clone enumeration).
    edges: u32,
}

impl State {
    const fn new(len: u32, link: u32, last_end: u32, prev_end: u32) -> Self {
        Self {
            len,
            link,
            last_end,
            prev_end,
            edges: NONE,
        }
    }
}

/// Linear-probing hash table `(state, token) -> state` (load <= 3/4) plus per-state edge chains.
#[derive(Clone, Debug)]
struct EdgeTable {
    keys: Vec<u64>,
    vals: Vec<u32>,
    /// Random odd multiplier (multiply-shift hashing), fixed per instance.
    mul: u64,
    shift: u32,
    len: usize,
    /// `(token, next)` singly linked per source state.
    chain: Vec<(u32, u32)>,
}

impl EdgeTable {
    const MIN_SLOTS: usize = 1 << 10;

    fn new() -> Self {
        Self {
            keys: vec![EMPTY; Self::MIN_SLOTS],
            vals: vec![0; Self::MIN_SLOTS],
            mul: Self::random_odd(),
            shift: 64 - Self::MIN_SLOTS.trailing_zeros(),
            len: 0,
            chain: Vec::new(),
        }
    }
    /// Lookup results never depend on the multiplier; only probe lengths do.
    fn random_odd() -> u64 {
        use std::hash::{BuildHasher, RandomState};
        RandomState::new().hash_one(0x5341_4D5F_4544_4745_u64) | 1
    }
    #[inline]
    fn key(state: u32, tok: u32) -> u64 {
        (u64::from(state) << 32) | u64::from(tok)
    }
    #[inline]
    fn slot(&self, key: u64) -> usize {
        (key.wrapping_mul(self.mul) >> self.shift) as usize
    }
    /// Slot holding `key`, or the empty slot where it would go.
    #[inline]
    fn probe(&self, key: u64) -> (usize, bool) {
        let mask = self.keys.len() - 1;
        let mut i = self.slot(key);
        loop {
            let k = self.keys[i];
            if k == key {
                return (i, true);
            }
            if k == EMPTY {
                return (i, false);
            }
            i = (i + 1) & mask;
        }
    }
    #[inline]
    fn get(&self, state: u32, tok: u32) -> Option<u32> {
        let (i, found) = self.probe(Self::key(state, tok));
        found.then(|| self.vals[i])
    }
    /// Existing target of `(from, tok)`, or insert `to` and return `None` (one probe).
    fn get_or_insert(&mut self, states: &mut [State], from: u32, tok: u32, to: u32) -> Option<u32> {
        if (self.len + 1) * 4 > self.keys.len() * 3 {
            self.grow(self.keys.len() * 2);
        }
        let key = Self::key(from, tok);
        let (i, found) = self.probe(key);
        if found {
            return Some(self.vals[i]);
        }
        self.keys[i] = key;
        self.vals[i] = to;
        self.len += 1;
        let st = &mut states[from as usize];
        debug_assert!(
            self.chain.len() < NONE as usize,
            "edge ID reached the sentinel"
        );
        self.chain.push((tok, st.edges));
        st.edges = (self.chain.len() - 1) as u32;
        None
    }
    /// Point `(from, tok)` at `new` if it currently points at `old`.
    fn redirect_if(&mut self, from: u32, tok: u32, old: u32, new: u32) -> bool {
        let (i, found) = self.probe(Self::key(from, tok));
        let hit = found && self.vals[i] == old;
        if hit {
            self.vals[i] = new;
        }
        hit
    }
    fn reserve(&mut self, extra_edges: usize) {
        let need = (self.len + extra_edges).saturating_mul(4) / 3 + 1;
        if need > self.keys.len() {
            self.grow(need.next_power_of_two());
        }
        self.chain.reserve(extra_edges);
    }
    fn grow(&mut self, slots: usize) {
        let old_keys = std::mem::replace(&mut self.keys, vec![EMPTY; slots]);
        let old_vals = std::mem::replace(&mut self.vals, vec![0; slots]);
        self.shift = 64 - slots.trailing_zeros();
        self.len = 0;
        for (k, v) in old_keys.into_iter().zip(old_vals) {
            if k != EMPTY {
                let (i, _) = self.probe(k);
                self.keys[i] = k;
                self.vals[i] = v;
                self.len += 1;
            }
        }
    }
    fn clear(&mut self) {
        self.keys.fill(EMPTY);
        self.len = 0;
        self.chain.clear();
    }
    #[cfg(test)]
    fn heap_bytes(&self) -> usize {
        self.keys.capacity() * 8 + self.vals.capacity() * 4 + self.chain.capacity() * 8
    }
}

/// Longest-suffix match: `end` is the history index of the matched occurrence's last token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SamHit {
    pub end: usize,
    pub suffix: usize,
}

/// Online suffix automaton over a token history.
#[derive(Clone, Debug)]
pub(crate) struct SuffixAutomaton {
    states: Vec<State>,
    edges: EdgeTable,
    last: u32,
    /// Indexed tokens (`<= max_tokens`).
    n: u32,
    /// All appended tokens, including those past `max_tokens`.
    seen: usize,
    max_tokens: u32,
    /// Ancestors updated with each new end position (bounds the per-token walk).
    recency_depth: usize,
    /// States shorter than this never receive recency updates and never match.
    min_len: u32,
    /// Suffix-link hops one query may take before giving up.
    max_hops: usize,
}

impl SuffixAutomaton {
    /// Default ancestor budget for recency updates per appended token.
    pub const RECENCY_DEPTH: usize = 8;
    /// Default suffix-link hop budget per query.
    pub const MAX_LINK_HOPS: usize = 64;
    /// Indexing cap: at most `2n` states and `3n` transitions stay below `u32::MAX`.
    pub const MAX_TOKENS: u32 = (NONE - 2) / 3;

    pub fn new(min_len: usize, recency_depth: usize) -> Self {
        Self {
            states: vec![State::new(0, NONE, NONE, NONE)],
            edges: EdgeTable::new(),
            last: ROOT,
            n: 0,
            seen: 0,
            max_tokens: Self::MAX_TOKENS,
            recency_depth,
            min_len: min_len.clamp(1, u32::MAX as usize) as u32,
            max_hops: Self::MAX_LINK_HOPS,
        }
    }
    #[cfg(test)]
    pub fn with_limits(mut self, max_tokens: u32, max_hops: usize) -> Self {
        self.max_tokens = max_tokens.min(Self::MAX_TOKENS);
        self.max_hops = max_hops;
        self
    }
    /// Appended tokens (including any past the indexing cap).
    pub fn len(&self) -> usize {
        self.seen
    }
    pub fn reset(&mut self) {
        self.states.truncate(1);
        self.states[0] = State::new(0, NONE, NONE, NONE);
        self.edges.clear();
        self.last = ROOT;
        self.n = 0;
        self.seen = 0;
    }
    /// Reserve room for `extra` more tokens.
    /// Measured on real Qwen4 traces: 1.2-1.7 states and 1.7-2.2 transitions per token.
    pub fn reserve(&mut self, extra: usize) {
        let extra = extra.min((self.max_tokens - self.n) as usize);
        self.states.reserve(extra.saturating_mul(7) / 4);
        self.edges.reserve(extra.saturating_mul(9) / 4);
    }
    /// `(states, transitions, table slots)` for memory sizing.
    #[cfg(test)]
    pub fn counts(&self) -> (usize, usize, usize) {
        (self.states.len(), self.edges.len, self.edges.keys.len())
    }
    #[cfg(test)]
    pub fn heap_bytes(&self) -> usize {
        self.states.capacity() * size_of::<State>() + self.edges.heap_bytes()
    }
    fn add_state(&mut self, st: State) -> u32 {
        debug_assert!(
            self.states.len() < NONE as usize,
            "state ID reached the sentinel"
        );
        self.states.push(st);
        (self.states.len() - 1) as u32
    }
    /// Append one token (ignored by the index past the token cap).
    pub fn push(&mut self, tok: u32) {
        self.seen += 1;
        if self.n >= self.max_tokens {
            return;
        }
        let pos = self.n;
        self.n += 1;
        let cur_len = self.states[self.last as usize].len + 1;
        let cur = self.add_state(State::new(cur_len, NONE, pos, NONE));
        let mut p = self.last;
        let mut q = NONE;
        while p != NONE {
            if let Some(to) = self.edges.get_or_insert(&mut self.states, p, tok, cur) {
                q = to;
                break;
            }
            p = self.states[p as usize].link;
        }
        let link = if p == NONE {
            ROOT
        } else {
            let p_len = self.states[p as usize].len;
            if p_len + 1 == self.states[q as usize].len {
                q
            } else {
                self.clone_state(p, q, tok)
            }
        };
        self.states[cur as usize].link = link;
        self.last = cur;
        self.note_end(link, pos);
    }
    fn clone_state(&mut self, mut p: u32, q: u32, tok: u32) -> u32 {
        let qs = self.states[q as usize];
        let p_len = self.states[p as usize].len;
        let clone = self.add_state(State::new(p_len + 1, qs.link, qs.last_end, qs.prev_end));
        let mut e = qs.edges;
        while e != NONE {
            let (t, next) = self.edges.chain[e as usize];
            if let Some(to) = self.edges.get(q, t) {
                self.edges.get_or_insert(&mut self.states, clone, t, to);
            }
            e = next;
        }
        while p != NONE && self.edges.redirect_if(p, tok, q, clone) {
            p = self.states[p as usize].link;
        }
        self.states[q as usize].link = clone;
        clone
    }
    /// Record end position `pos` on `t` and its suffix-link ancestors (bounded walk).
    fn note_end(&mut self, mut t: u32, pos: u32) {
        for _ in 0..self.recency_depth {
            if t == ROOT || t == NONE {
                return;
            }
            let st = &mut self.states[t as usize];
            if st.len < self.min_len {
                return;
            }
            if st.last_end != pos {
                st.prev_end = st.last_end;
                st.last_end = pos;
            }
            t = st.link;
        }
    }
    /// Longest suffix of `history ++ ext` occurring in the history with a continuation token.
    ///
    /// Returns `None` when that suffix is shorter than `min_len`, when the query exhausts its
    /// suffix-link hop budget, or past the indexing cap.
    pub fn longest_match(&self, ext: &[u32]) -> Option<SamHit> {
        self.longest_match_hops(ext).0
    }
    /// [`Self::longest_match`] plus the number of suffix-link hops taken.
    pub(crate) fn longest_match_hops(&self, ext: &[u32]) -> (Option<SamHit>, usize) {
        self.query(ext, self.max_hops)
    }
    /// [`Self::longest_match_hops`] with an explicit hop budget (test instrumentation).
    #[cfg(test)]
    pub(crate) fn longest_match_budget(
        &self,
        ext: &[u32],
        max_hops: usize,
    ) -> (Option<SamHit>, usize) {
        self.query(ext, max_hops)
    }
    fn query(&self, ext: &[u32], max_hops: usize) -> (Option<SamHit>, usize) {
        if self.seen != self.n as usize {
            return (None, 0);
        }
        let mut hops = 0usize;
        let (mut s, mut l) = (self.last, self.n);
        for (i, &c) in ext.iter().enumerate() {
            // Upper bound on the final length if the walk for `c` ends in state `t`.
            let reach = |t: u32| self.states[t as usize].len as usize + (ext.len() - i);
            let mut root_has_c = None;
            loop {
                if let Some(t) = self.edges.get(s, c) {
                    s = t;
                    l += 1;
                    break;
                }
                // Exact early exits: `c` never occurs, or no ancestor can reach `min_len`.
                let in_history =
                    *root_has_c.get_or_insert_with(|| self.edges.get(ROOT, c).is_some());
                if s == ROOT || !in_history {
                    s = ROOT;
                    l = 0;
                    break;
                }
                s = self.states[s as usize].link;
                l = self.states[s as usize].len;
                hops += 1;
                if hops > max_hops || reach(s) < self.min_len as usize {
                    return (None, hops);
                }
            }
        }
        loop {
            if s == ROOT || l < self.min_len {
                return (None, hops);
            }
            let st = self.states[s as usize];
            let end = if st.last_end.saturating_add(1) < self.n {
                st.last_end
            } else {
                st.prev_end
            };
            if end != NONE {
                let hit = SamHit {
                    end: end as usize,
                    suffix: l as usize,
                };
                return (Some(hit), hops);
            }
            s = st.link;
            l = self.states[s as usize].len;
            hops += 1;
            if hops > max_hops {
                return (None, hops);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u64) -> u64 {
        *seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        *seed >> 33
    }

    /// Brute force: longest `l` such that the length-`l` suffix of `hist ++ ext` ends at some
    /// `e <= n - 2` in `hist`; returns `(l, all valid ends, latest valid end)`.
    fn brute(hist: &[u32], ext: &[u32]) -> (usize, Vec<usize>) {
        let q: Vec<u32> = hist.iter().chain(ext).copied().collect();
        let n = hist.len();
        let mut best = (0usize, Vec::new());
        for e in 0..n.saturating_sub(1) {
            let mut l = 0;
            while l <= e && hist[e - l] == q[q.len() - 1 - l] {
                l += 1;
                if l == q.len() {
                    break;
                }
            }
            if l > best.0 {
                best = (l, vec![e]);
            } else if l == best.0 && l > 0 {
                best.1.push(e);
            }
        }
        best
    }

    #[test]
    fn sam_matches_brute_force_longest_suffix_and_latest_end() {
        let mut seed = 7u64;
        for case in 0..300 {
            let alpha = 2 + (case % 5) as u64;
            let n = 1 + (lcg(&mut seed) % 120) as usize;
            let hist: Vec<u32> = (0..n).map(|_| (lcg(&mut seed) % alpha) as u32).collect();
            let ext: Vec<u32> = (0..(lcg(&mut seed) % 4))
                .map(|_| (lcg(&mut seed) % alpha) as u32)
                .collect();
            let mut exact = SuffixAutomaton::new(1, usize::MAX).with_limits(u32::MAX, usize::MAX);
            let mut bounded = SuffixAutomaton::new(1, 2).with_limits(u32::MAX, 3);
            for &t in &hist {
                exact.push(t);
                bounded.push(t);
            }
            let (bl, ends) = brute(&hist, &ext);
            match exact.longest_match(&ext) {
                None => assert_eq!(bl, 0, "case {case}: hist={hist:?} ext={ext:?}"),
                Some(h) => {
                    assert_eq!(h.suffix, bl, "case {case}: hist={hist:?} ext={ext:?}");
                    assert_eq!(Some(&h.end), ends.last(), "case {case}: latest end");
                }
            }
            // Bounded hops may give up (`None`) but never return a wrong length or end.
            if let Some(h) = bounded.longest_match(&ext) {
                assert_eq!(h.suffix, bl, "case {case}: bounded length");
                assert!(
                    ends.contains(&h.end),
                    "case {case}: bounded end must be valid"
                );
            }
        }
    }

    #[test]
    fn sam_reset_and_min_len() {
        let mut sam = SuffixAutomaton::new(4, SuffixAutomaton::RECENCY_DEPTH);
        for t in [1, 2, 3, 9, 1, 2, 3] {
            sam.push(t);
        }
        assert_eq!(sam.longest_match(&[]), None);
        assert_eq!(sam.longest_match(&[9]), Some(SamHit { end: 3, suffix: 4 }));
        assert_eq!(sam.longest_match(&[7]), None);
        for t in [9, 1, 2, 3, 9] {
            sam.push(t);
        }
        assert_eq!(sam.longest_match(&[]), Some(SamHit { end: 7, suffix: 8 }));
        sam.reset();
        assert_eq!(sam.len(), 0);
        assert_eq!(sam.longest_match(&[1, 2, 3, 4]), None);
    }

    #[test]
    fn sam_periodic_history_queries_stay_bounded() {
        const N: u32 = 20_000;
        let (a, b) = (7u32, 9u32);
        for lead_b in [false, true] {
            let mut sam = SuffixAutomaton::new(4, SuffixAutomaton::RECENCY_DEPTH);
            let mut unbounded = SuffixAutomaton::new(4, SuffixAutomaton::RECENCY_DEPTH)
                .with_limits(u32::MAX, usize::MAX);
            if lead_b {
                sam.push(b);
                unbounded.push(b);
            }
            let mut queries = 0usize;
            for i in 1..=N {
                sam.push(a);
                unbounded.push(a);
                if i % 250 != 0 {
                    continue;
                }
                queries += 1;
                let n = sam.len();
                for ext in [&[b][..], &[a, b], &[b, a, a, a]] {
                    let (hit, hops) = sam.longest_match_hops(ext);
                    assert_eq!(hit, None, "lead_b={lead_b} i={i} ext={ext:?}");
                    assert!(hops <= SuffixAutomaton::MAX_LINK_HOPS + 1, "hops={hops}");
                }
                let (hit, hops) = sam.longest_match_hops(&[a]);
                assert!(hops <= 2, "matching continuation stays O(1): {hops} hops");
                assert_eq!(
                    hit,
                    Some(SamHit {
                        end: n - 2,
                        suffix: i as usize - 1
                    })
                );
                if lead_b && i == N {
                    // Without the budget this query walks the whole `a^N` link chain.
                    let (_, deep) = unbounded.longest_match_hops(&[b]);
                    assert!(deep as u32 > N - 8, "unbounded walk took {deep} hops");
                }
            }
            assert_eq!(queries, (N / 250) as usize);
        }
    }

    #[test]
    fn sam_recency_beyond_depth_returns_older_valid_end() {
        // c a^5 d a^20 e a^5: the final `a^5` state is more than 8 suffix links away from the
        // positions of the last `a`s of the long run, so the bounded walk never records them.
        let (a, c, d, e) = (2u32, 1u32, 3u32, 4u32);
        let mut hist = vec![c];
        hist.extend([a; 5]);
        hist.push(d);
        hist.extend([a; 20]);
        hist.push(e);
        hist.extend([a; 5]);
        let mut bounded = SuffixAutomaton::new(1, SuffixAutomaton::RECENCY_DEPTH);
        let mut exact = SuffixAutomaton::new(1, usize::MAX);
        for &t in &hist {
            bounded.push(t);
            exact.push(t);
        }
        let he = exact.longest_match(&[]).expect("exact hit");
        let hb = bounded.longest_match(&[]).expect("bounded hit");
        assert_eq!(he, SamHit { end: 26, suffix: 5 });
        assert_eq!(hb.suffix, 5);
        assert!(hb.end < he.end, "bounded end is older: {hb:?}");
        assert!(
            hist[hb.end + 1 - 5..=hb.end].iter().all(|&t| t == a),
            "valid occurrence"
        );
    }

    #[test]
    fn sam_token_cap_stops_indexing_without_sentinel_ids() {
        let mut sam = SuffixAutomaton::new(1, 8).with_limits(10, 64);
        for t in 0..30u32 {
            sam.push(t % 3);
        }
        assert_eq!(sam.len(), 30);
        assert!(sam.counts().0 <= 2 * 10);
        assert_eq!(sam.longest_match(&[]), None);
        assert_eq!(sam.longest_match(&[0, 1]), None);
        sam.reset();
        for t in [5, 6, 5, 6] {
            sam.push(t);
        }
        assert_eq!(sam.longest_match(&[]), Some(SamHit { end: 1, suffix: 2 }));
        assert!(u64::from(SuffixAutomaton::MAX_TOKENS) * 3 < u64::from(NONE));
    }

    #[test]
    fn sam_results_do_not_depend_on_hash_multiplier() {
        let (mut x, mut y) = (SuffixAutomaton::new(1, 8), SuffixAutomaton::new(1, 8));
        x.edges.mul = 0x9e37_79b9_7f4a_7c15;
        y.edges.mul = 0xd1b5_4a32_d192_ed03;
        assert_ne!(x.edges.mul, y.edges.mul, "distinct odd multipliers");
        let mut seed = 11u64;
        for _ in 0..5_000 {
            let t = (lcg(&mut seed) % 7) as u32;
            x.push(t);
            y.push(t);
            let ext = [(lcg(&mut seed) % 7) as u32];
            assert_eq!(x.longest_match(&ext), y.longest_match(&ext));
        }
    }
}
