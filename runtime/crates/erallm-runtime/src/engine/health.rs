//! Shared device operational health state machine (`DeviceHealthState`) and per-device GPU
//! contention epoch tracking (`ContentionTracker`, `ContentionGuard`, `ContentionRegistry`)
//! (`#![forbid(unsafe_code)]`).

use std::collections::HashMap;
use std::hash::Hash;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak};

use crate::error::{Result, RuntimeError};

/// Device operational health and live-session validity guard.
///
/// - `quarantined`: permanent fail-closed latch (e.g. an unconfirmed timed-out Metal CB) that
///   rejects every subsequent `reset`, `prefill_step`, `decode_step`, and sampled spec call.
/// - `session_invalid`: set after any live GPU/FFI mutation failure and cleared only by a
///   subsequent successful `reset()`.
#[derive(Clone, Debug, Default)]
pub struct DeviceHealthState {
    quarantined: bool,
    quarantine_reason: Option<String>,
    session_invalid: bool,
    session_err: Option<String>,
}

impl DeviceHealthState {
    /// True if the device has been permanently quarantined.
    pub fn is_quarantined(&self) -> bool {
        self.quarantined
    }

    /// True if the live session was invalidated by a mutation error and awaits `reset()`.
    pub fn is_session_invalid(&self) -> bool {
        self.session_invalid
    }

    /// Fail closed if permanently quarantined.
    pub fn ensure_operational(&self) -> Result<()> {
        if self.quarantined {
            let reason = self
                .quarantine_reason
                .as_deref()
                .unwrap_or("unconfirmed GPU command timeout");
            return Err(RuntimeError::Runtime(format!(
                "device permanently quarantined and cannot be reused: {reason}"
            )));
        }
        Ok(())
    }

    /// Fail closed if permanently quarantined OR if the live session awaits `reset()`.
    pub fn ensure_session_valid(&self) -> Result<()> {
        self.ensure_operational()?;
        if self.session_invalid {
            let reason = self
                .session_err
                .as_deref()
                .unwrap_or("previous GPU execution error");
            return Err(RuntimeError::Runtime(format!(
                "device session invalidated after failure; call reset() before continuing: {reason}"
            )));
        }
        Ok(())
    }

    /// Permanently quarantine the device and invalidate the live session.
    pub fn latch_quarantine(&mut self, reason: impl Into<String>) {
        let msg = reason.into();
        if !self.quarantined {
            self.quarantined = true;
            self.quarantine_reason = Some(msg.clone());
        }
        self.session_invalid = true;
        if self.session_err.is_none() {
            self.session_err = Some(msg);
        }
    }

    /// Mark the live session invalid until `reset()` succeeds.
    pub fn invalidate_session(&mut self, reason: impl Into<String>) {
        self.session_invalid = true;
        self.session_err = Some(reason.into());
    }

    /// Clear transient session invalidation on `reset()` (never clears permanent quarantine).
    pub fn clear_session_on_reset(&mut self) -> Result<()> {
        self.ensure_operational()?;
        self.session_invalid = false;
        self.session_err = None;
        Ok(())
    }
}

/// Per-device GPU contention epoch tracker for online [`crate::RoundCostTable`] calibration.
pub struct ContentionTracker {
    epoch: AtomicU64,
    active: AtomicUsize,
}

impl Default for ContentionTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl ContentionTracker {
    /// Construct an idle tracker at epoch 0.
    pub const fn new() -> Self {
        Self {
            epoch: AtomicU64::new(0),
            active: AtomicUsize::new(0),
        }
    }

    /// Increment the contention epoch and return the new epoch value.
    pub fn bump(&self) -> u64 {
        self.epoch.fetch_add(1, Ordering::AcqRel) + 1
    }

    /// Current monotonic contention epoch.
    pub fn current(&self) -> u64 {
        self.epoch.load(Ordering::Acquire)
    }

    /// Begin a tracked GPU operation; overlapping operations on the same tracker automatically
    /// bump the epoch so every overlapping guard reports `epoch_moved() == true`.
    pub fn begin_op(self: &Arc<Self>) -> ContentionGuard {
        let start_epoch = self.epoch.load(Ordering::Acquire);
        let prev = self.active.fetch_add(1, Ordering::AcqRel);
        if prev > 0 {
            self.epoch.fetch_add(1, Ordering::AcqRel);
        }
        ContentionGuard {
            tracker: Arc::clone(self),
            start_epoch,
        }
    }
}

/// RAII scope tracking whether another GPU operation or external signal overlapped this op.
pub struct ContentionGuard {
    tracker: Arc<ContentionTracker>,
    start_epoch: u64,
}

impl ContentionGuard {
    /// True iff the contention epoch moved since this guard was created.
    pub fn epoch_moved(&self) -> bool {
        self.tracker.current() != self.start_epoch
    }
}

impl Drop for ContentionGuard {
    fn drop(&mut self) {
        self.tracker.active.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Weak-referenced registry binding one [`ContentionTracker`] per physical device key `K`.
///
/// Reclaims dropped trackers automatically and never allocates entries for unused device keys
/// on [`Self::notify_epoch`].
pub struct ContentionRegistry<K: Eq + Hash + Copy> {
    map: Mutex<HashMap<K, Weak<ContentionTracker>>>,
}

impl<K: Eq + Hash + Copy> Default for ContentionRegistry<K> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: Eq + Hash + Copy> ContentionRegistry<K> {
    /// Create an empty registry.
    pub fn new() -> Self {
        Self {
            map: Mutex::new(HashMap::new()),
        }
    }

    /// Look up or create the weak-registered tracker bound to `key`.
    pub fn for_key(&self, key: K) -> Arc<ContentionTracker> {
        let mut guard = self.map.lock().unwrap_or_else(|e| e.into_inner());
        guard.retain(|_, w| w.strong_count() > 0);
        if let Some(existing) = guard.get(&key).and_then(Weak::upgrade) {
            return existing;
        }
        let fresh = Arc::new(ContentionTracker::new());
        guard.insert(key, Arc::downgrade(&fresh));
        fresh
    }

    /// Signal external GPU contention on `key` iff an active tracker exists; returns `0` when absent.
    pub fn notify_epoch(&self, key: K) -> u64 {
        let mut guard = self.map.lock().unwrap_or_else(|e| e.into_inner());
        match guard.get(&key).and_then(Weak::upgrade) {
            Some(tracker) => tracker.bump(),
            None => {
                guard.remove(&key);
                0
            }
        }
    }

    /// True if `key` currently has an entry in the registry (diagnostic / test helper).
    pub fn contains_key(&self, key: K) -> bool {
        let guard = self.map.lock().unwrap_or_else(|e| e.into_inner());
        guard.contains_key(&key)
    }
}
