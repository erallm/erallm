//! Byte-bounded LRU index for Hybrid Prefix Cache snapshots (`GDN + Conv + PLE + QSA + MTP`).

use std::collections::VecDeque;

struct PrefixEntry<V> {
    tokens: Vec<u32>,
    hash: u64,
    bytes: usize,
    value: V,
}

/// Byte-bounded LRU index for Hybrid Prefix Cache snapshots (`GDN + Conv + PLE + QSA + MTP`).
///
/// Guarantees ZERO hash-collision false hits by comparing exact token slices on every lookup.
pub struct PrefixCacheIndex<V> {
    entries: VecDeque<PrefixEntry<V>>,
    max_bytes: usize,
    used_bytes: usize,
    min_prefix_len: usize,
}

impl<V> PrefixCacheIndex<V> {
    /// Construct an LRU prefix index capped at `max_bytes` total payload bytes.
    pub fn new(max_bytes: usize, min_prefix_len: usize) -> Self {
        Self {
            entries: VecDeque::new(),
            max_bytes,
            used_bytes: 0,
            min_prefix_len: min_prefix_len.max(1),
        }
    }

    /// Current cached payload bytes across all live entries.
    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    /// Number of cached snapshots.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the cache holds zero snapshots.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Find the longest cached prefix `<= prompt.len()` matching `prompt[..prefix_len]` exactly,
    /// promoting the matched entry to MRU and returning `(prefix_len, &V)`.
    pub fn lookup_longest(&mut self, prompt: &[u32]) -> Option<(usize, &V)> {
        if prompt.len() < self.min_prefix_len || self.entries.is_empty() {
            return None;
        }
        let mut best_idx: Option<usize> = None;
        let mut best_len = 0usize;
        for (i, e) in self.entries.iter().enumerate() {
            let elen = e.tokens.len();
            if elen <= prompt.len()
                && elen > best_len
                && Self::hash_tokens(&prompt[..elen]) == e.hash
                && e.tokens.as_slice() == &prompt[..elen]
            {
                best_len = elen;
                best_idx = Some(i);
            }
        }
        let idx = best_idx?;
        let entry = self.entries.remove(idx)?;
        self.entries.push_back(entry);
        let back = self.entries.back()?;
        Some((back.tokens.len(), &back.value))
    }

    /// Insert (or replace) a snapshot for `tokens` using `bytes` of host memory, evicting LRU
    /// entries until `used_bytes <= max_bytes`. Returns `true` if inserted, `false` if skipped.
    pub fn insert(&mut self, tokens: Vec<u32>, bytes: usize, value: V) -> bool {
        if tokens.len() < self.min_prefix_len || bytes > self.max_bytes {
            return false;
        }
        let hash = Self::hash_tokens(&tokens);
        if let Some(pos) = self
            .entries
            .iter()
            .position(|e| e.hash == hash && e.tokens == tokens)
        {
            if let Some(old) = self.entries.remove(pos) {
                self.used_bytes = self.used_bytes.saturating_sub(old.bytes);
            }
        }
        let max_before_insert = self.max_bytes - bytes;
        while self.used_bytes > max_before_insert {
            let Some(evicted) = self.entries.pop_front() else {
                break;
            };
            self.used_bytes = self.used_bytes.saturating_sub(evicted.bytes);
        }
        self.used_bytes += bytes;
        self.entries.push_back(PrefixEntry {
            tokens,
            hash,
            bytes,
            value,
        });
        true
    }

    fn hash_tokens(toks: &[u32]) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for &t in toks {
            h ^= u64::from(t);
            h = h.wrapping_mul(0x0000_0100_0000_01b3u64);
        }
        h ^ (toks.len() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15u64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_cache_longest_match_and_lru_eviction() {
        let mut cache = PrefixCacheIndex::new(100, 4);
        cache.insert(vec![1, 2, 3, 4], 40, "a");
        cache.insert(vec![1, 2, 3, 4, 5, 6], 40, "b");
        assert_eq!(
            cache.lookup_longest(&[1, 2, 3, 4, 5, 6, 7]),
            Some((6, &"b"))
        );
        assert_eq!(cache.lookup_longest(&[1, 2, 3, 4, 9]), Some((4, &"a")));
        cache.insert(vec![9, 8, 7, 6], 50, "c");
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.lookup_longest(&[1, 2, 3, 4, 5, 6]), Some((4, &"a")));
        assert_eq!(cache.lookup_longest(&[9, 8, 7, 6]), Some((4, &"c")));

        // Overflow-safe budget check at max_bytes == usize::MAX.
        let mut big = PrefixCacheIndex::new(usize::MAX, 4);
        let half_plus = (usize::MAX / 2) + 16;
        assert!(big.insert(vec![1, 2, 3, 4], half_plus, "first"));
        assert!(big.insert(vec![5, 6, 7, 8], half_plus, "second"));
        assert_eq!(big.len(), 1);
        assert_eq!(big.used_bytes(), half_plus);
        assert_eq!(big.lookup_longest(&[5, 6, 7, 8]), Some((4, &"second")));
        assert!(!big.insert(vec![1, 2], 1, "too_short"));
    }
}
