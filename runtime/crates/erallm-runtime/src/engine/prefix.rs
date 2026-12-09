//! Shared host-RAM LRU Hybrid Prefix Cache container ([`HybridPrefixCache`]) over
//! [`crate::PrefixCacheIndex`] with monotonic engine-origin tagging, corruption fail-closed
//! guards, pre-allocation budget checks, and accurate 1-evicts-2 store accounting
//! (`#![forbid(unsafe_code)]`).

use std::sync::atomic::{AtomicU64, Ordering};

use crate::speculative::PrefixCacheIndex;

static NEXT_ENGINE_ID: AtomicU64 = AtomicU64::new(1);

fn alloc_engine_id() -> u64 {
    loop {
        let id = NEXT_ENGINE_ID.fetch_add(1, Ordering::Relaxed);
        if id != 0 {
            return id;
        }
    }
}

/// Engine-origin stamped prefix snapshot stored inside [`HybridPrefixCache`].
#[derive(Clone, Debug)]
pub struct StampedPrefixSnapshot<S> {
    /// Engine instance that produced the snapshot.
    pub origin_engine_id: u64,
    /// Prefix length in tokens.
    pub prefix_len: usize,
    /// Snapshot payload size in bytes.
    pub payload_bytes: usize,
    /// Greedy first token after the prefix, if recorded.
    pub greedy_tok0: Option<u32>,
    /// Backend-specific snapshot payload.
    pub payload: S,
}

impl<S> StampedPrefixSnapshot<S> {
    /// Construct a stamped snapshot bound to `origin_engine_id`.
    pub fn new(
        origin_engine_id: u64,
        prefix_len: usize,
        payload_bytes: usize,
        greedy_tok0: Option<u32>,
        payload: S,
    ) -> Self {
        Self {
            origin_engine_id,
            prefix_len,
            payload_bytes,
            greedy_tok0,
            payload,
        }
    }
}

/// Byte-bounded LRU cache of [`StampedPrefixSnapshot<S>`] shared by Metal and CUDA adapters.
pub struct HybridPrefixCache<S> {
    engine_id: u64,
    enabled: bool,
    device_corrupted: bool,
    max_bytes: usize,
    min_prefix_len: usize,
    index: PrefixCacheIndex<StampedPrefixSnapshot<S>>,
    hits_exact: u64,
    hits_partial: u64,
    misses: u64,
    stores: u64,
}

impl<S> HybridPrefixCache<S> {
    /// Create a new cache instance with a unique non-zero `engine_id`.
    pub fn new(enabled: bool, max_bytes: usize, min_prefix_len: usize) -> Self {
        let min_len = min_prefix_len.max(1);
        Self {
            engine_id: alloc_engine_id(),
            enabled: enabled && max_bytes > 0,
            device_corrupted: false,
            max_bytes,
            min_prefix_len: min_len,
            index: PrefixCacheIndex::new(max_bytes, min_len),
            hits_exact: 0,
            hits_partial: 0,
            misses: 0,
            stores: 0,
        }
    }

    /// Engine instance id that owns this cache.
    pub fn engine_id(&self) -> u64 {
        self.engine_id
    }

    /// Byte budget.
    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    /// Minimum cacheable prefix length.
    pub fn min_prefix_len(&self) -> usize {
        self.min_prefix_len
    }

    /// True iff enabled, budget > 0, and device is not marked corrupted.
    pub fn is_active(&self) -> bool {
        self.enabled && !self.device_corrupted
    }

    /// Whether the cache was marked corrupted and must not serve hits.
    pub fn is_corrupted(&self) -> bool {
        self.device_corrupted
    }

    /// Disable lookups and stores after a GPU/FFI error until `clear_corrupted()` on `reset()`.
    pub fn mark_corrupted(&mut self) {
        self.device_corrupted = true;
    }

    /// Clear the corrupted flag.
    pub fn clear_corrupted(&mut self) {
        self.device_corrupted = false;
    }

    /// Pre-allocation budget check so oversized snapshots are skipped before any host copy.
    pub fn fits_budget(&self, estimated_bytes: usize) -> bool {
        self.is_active() && estimated_bytes <= self.max_bytes
    }

    /// Number of cached snapshots.
    pub fn len(&self) -> usize {
        self.index.len()
    }

    /// Whether the cache holds no snapshots.
    pub fn is_empty(&self) -> bool {
        self.index.len() == 0
    }

    /// Bytes currently used.
    pub fn used_bytes(&self) -> usize {
        self.index.used_bytes()
    }

    /// Exact-length hit count.
    pub fn hits_exact(&self) -> u64 {
        self.hits_exact
    }

    /// Partial-prefix hit count.
    pub fn hits_partial(&self) -> u64 {
        self.hits_partial
    }

    /// Miss count.
    pub fn misses(&self) -> u64 {
        self.misses
    }

    /// Store count.
    pub fn stores(&self) -> u64 {
        self.stores
    }

    /// Exact plus partial hits.
    pub fn total_hits(&self) -> u64 {
        self.hits_exact.saturating_add(self.hits_partial)
    }

    /// Record an exact hit.
    pub fn record_hit_exact(&mut self) {
        self.hits_exact = self.hits_exact.saturating_add(1);
    }

    /// Record a partial hit.
    pub fn record_hit_partial(&mut self) {
        self.hits_partial = self.hits_partial.saturating_add(1);
    }

    /// Record a miss.
    pub fn record_miss(&mut self) {
        self.misses = self.misses.saturating_add(1);
    }

    /// Look up the longest validated cached prefix for `prompt`.
    ///
    /// When `allow_exact == false` (e.g. CUDA `StepMode::Logits` which requires at least one
    /// suffix token to emit logits), searches only strict prefixes `&prompt[..prompt.len() - 1]`.
    pub fn lookup_longest<F>(
        &mut self,
        prompt: &[u32],
        allow_exact: bool,
        validate: F,
    ) -> Option<(usize, &StampedPrefixSnapshot<S>)>
    where
        F: Fn(&StampedPrefixSnapshot<S>) -> bool,
    {
        if !self.is_active() {
            return None;
        }
        let query = if allow_exact {
            prompt
        } else if prompt.len() > 1 {
            &prompt[..prompt.len() - 1]
        } else {
            return None;
        };
        let eid = self.engine_id;
        let (plen, snap) = self.index.lookup_longest(query)?;
        if snap.origin_engine_id != eid || snap.prefix_len != plen || !validate(snap) {
            return None;
        }
        Some((plen, snap))
    }

    /// Insert a stamped snapshot after checking active state, origin ID, length, and byte cap.
    ///
    /// Returns `true` and increments `stores` even when one larger entry evicts two smaller entries.
    pub fn insert(&mut self, tokens: Vec<u32>, snap: StampedPrefixSnapshot<S>) -> bool {
        let bytes = snap.payload_bytes;
        if !self.is_active()
            || snap.origin_engine_id != self.engine_id
            || snap.prefix_len != tokens.len()
            || tokens.len() < self.min_prefix_len
            || bytes > self.max_bytes
        {
            return false;
        }
        self.index.insert(tokens, bytes, snap);
        self.stores = self.stores.saturating_add(1);
        true
    }
}
