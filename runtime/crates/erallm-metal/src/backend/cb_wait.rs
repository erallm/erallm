//! ADR-0003 Rank 2 bounded Metal command-buffer waits.
//!
//! `ERALLM_METAL_EVENT_WAIT=1` (opt-in until quiet M4 ABBA + `MTL_SHADER_VALIDATION=1`) registers
//! an `addCompletedHandler:` block BEFORE `commit` that signals an `Arc<CbSignal>` (`Mutex<bool>`
//! and `Condvar`); the host then blocks in `Condvar::wait_timeout` until the handler fires or
//! `Q38_CB_TIMEOUT` elapses, with zero sleep polling. Default (`0` / unset) uses the legacy
//! `50 us` `status()` polling loop.
//!
//! `metal 0.33` does not re-export the `block` crate, so the handler is a hand-built Clang ABI
//! stack block (`_NSConcreteStackBlock`, `BLOCK_HAS_COPY_DISPOSE | BLOCK_HAS_SIGNATURE`). The
//! stack block stores a raw pointer produced by `Arc::into_raw(Arc::clone(signal))` guarded by an
//! RAII `RawSignalGuard` on the registering frame; Metal `Block_copy`s the block inside
//! `addCompletedHandler:`, where `copy_helper` increments the `Arc` strong count for each heap
//! copy and `dispose_helper` decrements it on release, so every `Arc` raw-pointer precondition
//! holds across 0, 1, or N copies with zero use-after-free and zero lost wakeups.

use std::ffi::{c_char, c_int, c_ulong, c_void};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use metal::{CommandBuffer, CommandBufferRef, MTLCommandBufferStatus};

use super::guards::CbStatus;

/// `Q38_CB_TIMEOUT` (seconds, default `30`) applied per committed command buffer.
pub(crate) fn cb_timeout_secs() -> f64 {
    static LIM: OnceLock<f64> = OnceLock::new();
    *LIM.get_or_init(|| {
        std::env::var("Q38_CB_TIMEOUT")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(30.0)
    })
}

/// Map an observed command-buffer status to a terminal [`CbStatus`] (`None` = still in flight).
pub(crate) fn terminal_status(status: MTLCommandBufferStatus) -> Option<CbStatus> {
    match status {
        MTLCommandBufferStatus::Completed => Some(CbStatus::Completed),
        MTLCommandBufferStatus::Error => Some(CbStatus::GpuError),
        _ => None,
    }
}

/// Legacy (`ERALLM_METAL_EVENT_WAIT=0`) bounded `50 us` sleep-poll wait.
pub(crate) fn poll_cb_status(cb: &CommandBufferRef, lim: f64) -> CbStatus {
    let t0 = Instant::now();
    loop {
        if let Some(s) = terminal_status(cb.status()) {
            return s;
        }
        if t0.elapsed().as_secs_f64() > lim {
            return CbStatus::TimedOut;
        }
        std::thread::sleep(Duration::from_micros(50));
    }
}

/// One-shot completion latch signalled by the Metal completed-handler thread.
#[derive(Debug, Default)]
pub(crate) struct CbSignal {
    done: Mutex<bool>,
    cv: Condvar,
}

impl CbSignal {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Latch `done = true` and wake every waiter. Never panics (poison-tolerant).
    pub(crate) fn signal(&self) {
        let mut done = self.done.lock().unwrap_or_else(|e| e.into_inner());
        *done = true;
        drop(done);
        self.cv.notify_all();
    }

    #[cfg(test)]
    pub(crate) fn is_signalled(&self) -> bool {
        *self.done.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Block until signalled or `timeout` elapses (spurious-wakeup safe, monotonic deadline).
    /// Returns `true` iff the latch was signalled, including a signal that preceded this call.
    pub(crate) fn wait_timeout(&self, timeout: Duration) -> bool {
        let deadline = Instant::now().checked_add(timeout);
        let mut done = self.done.lock().unwrap_or_else(|e| e.into_inner());
        while !*done {
            let remaining = match deadline {
                Some(d) => d.saturating_duration_since(Instant::now()),
                None => Duration::from_secs(u64::from(u32::MAX)),
            };
            if remaining.is_zero() {
                return false;
            }
            done = match self.cv.wait_timeout(done, remaining) {
                Ok((g, _)) => g,
                Err(e) => e.into_inner().0,
            };
        }
        true
    }
}

const BLOCK_HAS_COPY_DISPOSE: c_int = 1 << 25;
const BLOCK_HAS_SIGNATURE: c_int = 1 << 30;

#[repr(C)]
struct BlockDescriptor {
    reserved: c_ulong,
    size: c_ulong,
    copy_helper: unsafe extern "C" fn(*mut c_void, *const c_void),
    dispose_helper: unsafe extern "C" fn(*const c_void),
    signature: *const c_char,
}

/// Clang block literal capturing one `*const CbSignal` (`void (^)(id<MTLCommandBuffer>)`).
#[repr(C)]
struct SignalBlock {
    isa: *const c_void,
    flags: c_int,
    reserved: c_int,
    invoke: unsafe extern "C" fn(*mut SignalBlock, *mut c_void),
    descriptor: *const BlockDescriptor,
    signal: *const CbSignal,
}

struct SyncDescriptor(BlockDescriptor);
// SAFETY: immutable static data (function pointers + a `'static` C string literal).
unsafe impl Sync for SyncDescriptor {}

static SIGNAL_BLOCK_DESCRIPTOR: SyncDescriptor = SyncDescriptor(BlockDescriptor {
    reserved: 0,
    size: size_of::<SignalBlock>() as c_ulong,
    copy_helper: signal_block_copy,
    dispose_helper: signal_block_dispose,
    signature: c"v16@?0@8".as_ptr(),
});

extern "C" {
    static _NSConcreteStackBlock: [*const c_void; 32];
}

unsafe extern "C" fn signal_block_invoke(block: *mut SignalBlock, _cb: *mut c_void) {
    // SAFETY: `block` is a live copy holding one `Arc` strong reference to `signal`.
    unsafe { (*(*block).signal).signal() };
}

unsafe extern "C" fn signal_block_copy(dst: *mut c_void, src: *const c_void) {
    // SAFETY: `src->signal` was created by `Arc::into_raw` and its stack `RawSignalGuard` stays
    // live across the whole `_Block_copy` call; taking one strong reference owns this heap copy.
    unsafe {
        let raw = (*src.cast::<SignalBlock>()).signal;
        Arc::increment_strong_count(raw);
        (*dst.cast::<SignalBlock>()).signal = raw;
    }
}

unsafe extern "C" fn signal_block_dispose(src: *const c_void) {
    // SAFETY: `src->signal` came from `Arc::into_raw` and balances exactly one `signal_block_copy`
    // increment for this heap copy.
    unsafe { Arc::decrement_strong_count((*src.cast::<SignalBlock>()).signal) };
}

/// RAII guard reclaiming the stack-owned `Arc::into_raw` reference after `addCompletedHandler:`
/// returns or unwinds (independent of whether libclosure copied the stack block 0, 1, or N times).
struct RawSignalGuard(*const CbSignal);

impl Drop for RawSignalGuard {
    fn drop(&mut self) {
        // SAFETY: `self.0` was created by `Arc::into_raw(Arc::clone(signal))` in `new_stack`
        // and is reclaimed exactly once here.
        unsafe { drop(Arc::from_raw(self.0)) };
    }
}

impl SignalBlock {
    fn new_stack(signal: &Arc<CbSignal>) -> (Self, RawSignalGuard) {
        let raw = Arc::into_raw(Arc::clone(signal));
        let blk = Self {
            // Address-of a libSystem (libclosure) data symbol; never read or written.
            isa: std::ptr::addr_of!(_NSConcreteStackBlock).cast(),
            flags: BLOCK_HAS_COPY_DISPOSE | BLOCK_HAS_SIGNATURE,
            reserved: 0,
            invoke: signal_block_invoke,
            descriptor: &SIGNAL_BLOCK_DESCRIPTOR.0,
            signal: raw,
        };
        (blk, RawSignalGuard(raw))
    }
}

/// Register a completed handler on an UNCOMMITTED command buffer (Metal rejects handlers
/// added after `commit`). The returned latch is signalled on `Completed` or `Error`.
fn arm_completion(cb: &CommandBufferRef) -> Arc<CbSignal> {
    use metal::objc::{msg_send, sel, sel_impl};
    let sig = Arc::new(CbSignal::new());
    let (blk, _raw_guard) = SignalBlock::new_stack(&sig);
    let blk_ptr = std::ptr::addr_of!(blk).cast::<c_void>();
    // SAFETY: `blk` and `_raw_guard` outlive the call; Metal `Block_copy`s the handler before returning.
    let _: () = unsafe { msg_send![cb, addCompletedHandler: blk_ptr] };
    sig
}

/// A committed command buffer plus its optional completion latch (`None` = legacy polling).
pub(crate) struct TrackedCb {
    pub cb: CommandBuffer,
    sig: Option<Arc<CbSignal>>,
}

impl TrackedCb {
    /// Bounded wait preserving the legacy `Completed` / `GpuError` / `TimedOut` contract.
    pub(crate) fn wait(&self, lim: f64) -> CbStatus {
        match &self.sig {
            Some(sig) => event_wait_status(&self.cb, sig, lim),
            None => poll_cb_status(&self.cb, lim),
        }
    }
}

fn event_wait_status(cb: &CommandBufferRef, sig: &CbSignal, lim: f64) -> CbStatus {
    let t0 = Instant::now();
    let budget = Duration::try_from_secs_f64(lim).unwrap_or(Duration::MAX);
    if let Some(s) = terminal_status(cb.status()) {
        return s;
    }
    let signalled = sig.wait_timeout(budget);
    if let Some(s) = terminal_status(cb.status()) {
        return s;
    }
    if signalled {
        // Defensive: handler fired but status not yet terminal; finish on the legacy poll
        // within the SAME remaining budget so the timeout contract is unchanged.
        let rest = (lim - t0.elapsed().as_secs_f64()).max(0.0);
        return poll_cb_status(cb, rest);
    }
    CbStatus::TimedOut
}

/// Arm (when `ERALLM_METAL_EVENT_WAIT=1`) then commit `cb`, returning the tracked handle.
pub(crate) fn commit_tracked(cb: &CommandBufferRef) -> TrackedCb {
    let sig = super::rank2::event_wait_on().then(|| arm_completion(cb));
    cb.commit();
    TrackedCb {
        cb: cb.to_owned(),
        sig,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    extern "C" {
        fn _Block_copy(p: *const c_void) -> *mut c_void;
        fn _Block_release(p: *const c_void);
    }

    #[test]
    fn rank2_signal_before_wait_returns_immediately() {
        let s = CbSignal::new();
        s.signal();
        let t0 = Instant::now();
        assert!(s.wait_timeout(Duration::from_secs(5)));
        assert!(t0.elapsed() < Duration::from_secs(1));
        assert!(s.is_signalled());
    }

    #[test]
    fn rank2_unsignalled_wait_times_out_bounded() {
        let s = CbSignal::new();
        let t0 = Instant::now();
        assert!(!s.wait_timeout(Duration::from_millis(20)));
        let dt = t0.elapsed();
        assert!(dt >= Duration::from_millis(20) && dt < Duration::from_secs(5));
        assert!(!s.wait_timeout(Duration::ZERO));
    }

    #[test]
    fn rank2_cross_thread_signal_wakes_waiter() {
        let s = Arc::new(CbSignal::new());
        let s2 = Arc::clone(&s);
        let h = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(10));
            s2.signal();
        });
        assert!(s.wait_timeout(Duration::from_secs(10)));
        h.join().expect("signaller thread");
    }

    #[test]
    fn rank2_terminal_status_mapping_matches_legacy_poll() {
        use MTLCommandBufferStatus as S;
        assert_eq!(terminal_status(S::Completed), Some(CbStatus::Completed));
        assert_eq!(terminal_status(S::Error), Some(CbStatus::GpuError));
        for s in [S::NotEnqueued, S::Enqueued, S::Committed, S::Scheduled] {
            assert_eq!(terminal_status(s), None);
        }
    }

    #[test]
    fn rank2_block_abi_copy_invoke_dispose_balances_arc() {
        let sig = Arc::new(CbSignal::new());
        // 0-copy lifecycle: stack block + RAII guard drops cleanly back to strong_count == 1.
        {
            let (_blk, _guard) = SignalBlock::new_stack(&sig);
            assert_eq!(Arc::strong_count(&sig), 2);
        }
        assert_eq!(Arc::strong_count(&sig), 1);

        // 1-copy and 2-copy lifecycles via real libclosure `_Block_copy` / `_Block_release`.
        let (heap1, heap2) = {
            let (blk, _guard) = SignalBlock::new_stack(&sig);
            assert_eq!(Arc::strong_count(&sig), 2);
            // SAFETY: exercising the exact libclosure copy / invoke / release path Metal uses.
            unsafe {
                let h1 = _Block_copy(std::ptr::addr_of!(blk).cast());
                assert!(!h1.is_null());
                assert_eq!(Arc::strong_count(&sig), 3);
                let h2 = _Block_copy(std::ptr::addr_of!(blk).cast());
                assert!(!h2.is_null());
                assert_eq!(Arc::strong_count(&sig), 4);
                (h1, h2)
            }
        };
        // Stack guard dropped: only `sig` + 2 heap copies remain.
        assert_eq!(Arc::strong_count(&sig), 3);
        unsafe {
            let hb = heap1.cast::<SignalBlock>();
            ((*hb).invoke)(hb, std::ptr::null_mut());
            _Block_release(heap1);
            assert_eq!(Arc::strong_count(&sig), 2);
            _Block_release(heap2);
        }
        assert!(sig.is_signalled());
        assert_eq!(
            Arc::strong_count(&sig),
            1,
            "dispose helper releases every heap copy cleanly"
        );
    }
}
