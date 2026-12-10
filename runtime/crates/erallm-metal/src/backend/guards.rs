//! Cross-platform 0-GPU safety guards for `erallm-metal`: unwind-safe committed CB guard &
//! timeout quarantine reaper (B1/M2/M-B1), pre-mutation decode context checks (M2),
//! batched prefill GDN/fuse/pipeline gating (M1/M-M4a), and spec mode resolution (M4a/m-M3).

use std::any::Any;
use std::sync::{Mutex, MutexGuard};

pub(crate) use erallm_runtime::engine::{DeviceHealthState, SpecWidthPolicy};
use erallm_runtime::{Result, RuntimeError};

/// Terminal status of one submitted Metal command buffer after waiting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CbStatus {
    Completed,
    GpuError,
    TimedOut,
}

/// Aggregated outcome after draining ALL submitted command buffers without short-circuiting.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CbDrainOutcome {
    pub timed_out_indices: Vec<usize>,
    pub gpu_error_indices: Vec<usize>,
}

impl CbDrainOutcome {
    pub(crate) fn is_ok(&self) -> bool {
        self.timed_out_indices.is_empty() && self.gpu_error_indices.is_empty()
    }

    pub(crate) fn any_timeout(&self) -> bool {
        !self.timed_out_indices.is_empty()
    }

    pub(crate) fn to_result(&self, timeout_secs: f64) -> Result<()> {
        if self.any_timeout() {
            return Err(RuntimeError::Runtime(format!(
                "Metal command buffer timed out after {timeout_secs:.1}s (indices {:?}); device permanently quarantined",
                self.timed_out_indices
            )));
        }
        if !self.gpu_error_indices.is_empty() {
            return Err(RuntimeError::Runtime(format!(
                "Metal command buffer completed with GPU error (indices {:?})",
                self.gpu_error_indices
            )));
        }
        Ok(())
    }
}

/// Drain every submitted command buffer in order without short-circuiting when an earlier CB fails
/// or times out, ensuring no submitted CB is abandoned while still in flight.
pub(crate) fn drain_all_cbs<T, F>(cbs: &[T], mut wait_one: F) -> CbDrainOutcome
where
    F: FnMut(&T) -> CbStatus,
{
    let mut timed_out_indices = Vec::new();
    let mut gpu_error_indices = Vec::new();
    for (idx, cb) in cbs.iter().enumerate() {
        match wait_one(cb) {
            CbStatus::Completed => {}
            CbStatus::GpuError => gpu_error_indices.push(idx),
            CbStatus::TimedOut => timed_out_indices.push(idx),
        }
    }
    CbDrainOutcome {
        timed_out_indices,
        gpu_error_indices,
    }
}

/// Unwind-safe RAII guard recording submitted CBs IMMEDIATELY upon commit (B1/M2).
///
/// On normal completion, call [`finish`](Self::finish) to drain every committed CB. If dropped
/// without [`finish`](Self::finish) (e.g. a panic during CPU PLE gather or second-CB encoding
/// after `cb_a.commit()`), [`Drop`] drains all committed CBs, retains/quarantines timed-out CBs,
/// and invalidates the live session so no committed CB can ever escape draining on unwind.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) struct PendingCbGuard<'a, T, W, R>
where
    W: FnMut(&T) -> CbStatus,
    R: FnMut(T),
{
    cbs: Vec<T>,
    health: &'a mut DeviceHealthState,
    wait_one: W,
    retain_timed_out: R,
    on_error: fn(),
    timeout_secs: f64,
    disarmed: bool,
}

#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
impl<'a, T, W, R> PendingCbGuard<'a, T, W, R>
where
    W: FnMut(&T) -> CbStatus,
    R: FnMut(T),
{
    pub(crate) fn new(
        health: &'a mut DeviceHealthState,
        wait_one: W,
        retain_timed_out: R,
        on_error: fn(),
        timeout_secs: f64,
    ) -> Self {
        Self {
            cbs: Vec::with_capacity(2),
            health,
            wait_one,
            retain_timed_out,
            on_error,
            timeout_secs,
            disarmed: false,
        }
    }

    pub(crate) fn push_committed(&mut self, cb: T) {
        self.cbs.push(cb);
    }

    fn drain_committed(&mut self) -> Result<()> {
        let cbs = std::mem::take(&mut self.cbs);
        if cbs.is_empty() {
            return Ok(());
        }
        let outcome = drain_all_cbs(&cbs, &mut self.wait_one);
        if !outcome.is_ok() {
            (self.on_error)();
        }
        for (idx, cb) in cbs.into_iter().enumerate() {
            if outcome.timed_out_indices.contains(&idx) {
                (self.retain_timed_out)(cb);
            }
        }
        let res = outcome.to_result(self.timeout_secs);
        if outcome.any_timeout() {
            let msg = res
                .as_ref()
                .err()
                .map(ToString::to_string)
                .unwrap_or_else(|| "Metal command buffer timeout".into());
            self.health.latch_quarantine(msg);
        }
        res
    }

    pub(crate) fn finish(mut self) -> Result<()> {
        self.disarmed = true;
        self.drain_committed()
    }
}

impl<T, W, R> Drop for PendingCbGuard<'_, T, W, R>
where
    W: FnMut(&T) -> CbStatus,
    R: FnMut(T),
{
    fn drop(&mut self) {
        if !self.disarmed && !self.cbs.is_empty() {
            let _ = self.drain_committed();
            self.health
                .invalidate_session("panic while Metal command buffer was in flight");
        }
    }
}

struct QuarantinedHold {
    all_terminal: Box<dyn FnMut() -> bool + Send>,
    _owner: Box<dyn Any + Send>,
}

/// Process-wide deferred-drop reaper keeping timed-out CBs and their backing GPU/no-copy mmap
/// owners alive until EVERY retained CB reaches terminal completion (B1/M-B1).
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) struct QuarantineReaper {
    holds: Mutex<Vec<QuarantinedHold>>,
}

#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
impl QuarantineReaper {
    pub(crate) const fn new() -> Self {
        Self {
            holds: Mutex::new(Vec::new()),
        }
    }

    fn lock_holds(&self) -> MutexGuard<'_, Vec<QuarantinedHold>> {
        // M-B1: Recover poisoned mutex so future owners are never leaked and reap() keeps running.
        self.holds.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Reap completed holds, then park `owner` until `all_terminal()` becomes `true`.
    pub(crate) fn defer_until_terminal<F, O>(&self, mut all_terminal: F, owner: O)
    where
        F: FnMut() -> bool + Send + 'static,
        O: Any + Send + 'static,
    {
        self.reap();
        if all_terminal() {
            drop(owner);
            return;
        }
        self.lock_holds().push(QuarantinedHold {
            all_terminal: Box::new(all_terminal),
            _owner: Box::new(owner),
        });
    }

    /// Reclaim every entry whose retained CBs have all reached terminal state; returns live count.
    pub(crate) fn reap(&self) -> usize {
        let mut guard = self.lock_holds();
        guard.retain_mut(|hold| !(hold.all_terminal)());
        guard.len()
    }
}

#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn panic_payload_to_string(payload: Box<dyn Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown panic inside Metal backend".into()
    }
}

/// Overflow-safe pre-mutation context-ceiling check for prefill steps.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn check_prefill_context_fits(
    prompt_len: usize,
    max_context: usize,
    nslot: usize,
) -> Result<()> {
    if prompt_len > max_context || prompt_len.checked_add(2).is_none_or(|v| v > nslot) {
        return Err(RuntimeError::ContextLengthExceeded {
            prompt_tokens: prompt_len,
            max_context,
        });
    }
    Ok(())
}

/// Overflow-safe pre-mutation context-ceiling check for decode steps (M2).
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn check_decode_context_fits(
    c_val: usize,
    pos_val: usize,
    max_context: usize,
    nslot: usize,
) -> Result<()> {
    let pos_ok = pos_val.checked_add(1).is_some_and(|v| v <= max_context)
        && pos_val.checked_add(2).is_some_and(|v| v <= nslot);
    let c_ok = c_val.checked_add(2).is_some_and(|v| v <= nslot);
    if !pos_ok || !c_ok {
        return Err(RuntimeError::ContextLengthExceeded {
            prompt_tokens: pos_val.saturating_add(1),
            max_context,
        });
    }
    Ok(())
}

/// Overflow-safe element-index check against a raw Metal byte buffer (`elem_bytes` in `{4}`).
pub(crate) fn checked_elem_index(
    idx: usize,
    buf_bytes: usize,
    elem_bytes: usize,
    label: &str,
) -> Result<()> {
    if elem_bytes == 0 || idx >= buf_bytes / elem_bytes {
        return Err(RuntimeError::Runtime(format!(
            "{label}: element index {idx} out of bounds for {buf_bytes}-byte buffer (elem={elem_bytes}B)"
        )));
    }
    Ok(())
}

/// Overflow-safe byte-length check for contiguous `count` f32 elements (`count * 4 <= buf_bytes`).
pub(crate) fn checked_f32_slice_bytes(
    count: usize,
    buf_bytes: usize,
    label: &str,
) -> Result<usize> {
    let need = count.checked_mul(4).ok_or_else(|| {
        RuntimeError::Runtime(format!("{label}: byte count overflow (count={count})"))
    })?;
    if need > buf_bytes {
        return Err(RuntimeError::Runtime(format!(
            "{label}: need {need}B ({count} f32) but Metal buffer has {buf_bytes}B"
        )));
    }
    Ok(need)
}

/// Gate batched prompt prefill strictly on compatible FP32 GDN state, enabled kernel fusion
/// (`Q38_FUSE != 0`, avoiding `enc_hc.rs:363` assert), AND the required GDN prefill pipeline (M1/M-M4a).
#[cfg(test)]
pub(crate) fn batched_prefill_supported(
    allocated_prefill_m: usize,
    has_mega: bool,
    layers_support_batch: bool,
    fuse_enabled: bool,
    gdn_mode: Option<&str>,
    has_gdn_prefill_pipeline: bool,
) -> bool {
    batched_prefill_unmet(
        allocated_prefill_m,
        has_mega,
        layers_support_batch,
        fuse_enabled,
        gdn_mode,
        has_gdn_prefill_pipeline,
    )
    .is_none()
}

/// First unmet [`batched_prefill_supported`] prerequisite (`None` = batched prompt prefill runs), so a Wave 6A
/// open can name the exact conflict instead of silently running the prompt token by token.
pub(crate) fn batched_prefill_unmet(
    allocated_prefill_m: usize,
    has_mega: bool,
    layers_support_batch: bool,
    fuse_enabled: bool,
    gdn_mode: Option<&str>,
    has_gdn_prefill_pipeline: bool,
) -> Option<&'static str> {
    if allocated_prefill_m <= 1 {
        Some("allocated prefill rows <= 1")
    } else if has_mega {
        Some("Q38_MEGA megakernel")
    } else if !layers_support_batch {
        Some("a layer without STQ prefill (stq_pe + stq_gdn | stq_attn + 16-bit router)")
    } else if !fuse_enabled {
        Some("Q38_FUSE=0 (unfused kernels)")
    } else if gdn_mode != Some("fp32") {
        Some("non-FP32 GDN state (Q38_GDN must be f32r4 | f32r8)")
    } else if !has_gdn_prefill_pipeline {
        Some("missing GDN prefill pipeline")
    } else {
        None
    }
}

/// Active Metal speculative execution engine mode (M4a/m-M3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MetalSpecMode {
    /// Unified delayed-commit `MxDc` (`w in 1..=6`, FP32 GDN + fuse + DC enabled).
    MxDc,
    /// Compatible width-2 MTP (`w = 2`, non-MxDc / FP16-GDN / `r1` / DC off, fuse required).
    Mtp2Only,
    /// Pure `M = 1` serial standard decode (never pays MTP prefill or maintenance).
    Standard,
}

/// Resolve the active [`MetalSpecMode`] and reject explicitly requested fixed widths that the
/// loaded GDN/DC/fuse/MTP configuration cannot support (M4a + m-M3).
pub(crate) fn resolve_spec_mode(
    has_mtp: bool,
    has_lmh: bool,
    can_mx_dc: bool,
    has_mega: bool,
    fuse_enabled: bool,
    requested_width: SpecWidthPolicy,
) -> Result<MetalSpecMode> {
    // m-M3: Explicit `Fixed(1)` disables MTP cleanly for the entire session.
    if requested_width == SpecWidthPolicy::Fixed(1) {
        return Ok(MetalSpecMode::Standard);
    }
    let mode = if can_mx_dc && fuse_enabled {
        MetalSpecMode::MxDc
    } else if has_mtp && has_lmh && !has_mega && fuse_enabled {
        MetalSpecMode::Mtp2Only
    } else {
        MetalSpecMode::Standard
    };
    if let SpecWidthPolicy::Fixed(w) = requested_width {
        match mode {
            MetalSpecMode::MxDc => {}
            MetalSpecMode::Mtp2Only if w <= 2 => {}
            MetalSpecMode::Standard if w == 1 => {}
            _ => {
                return Err(RuntimeError::Config(format!(
                    "requested fixed Metal spec width w={w} is unsupported under active mode {mode:?} (can_mx_dc={can_mx_dc}, fuse={fuse_enabled}, has_mtp={has_mtp}, has_lmh={has_lmh}, mega={has_mega})"
                )));
            }
        }
    }
    Ok(mode)
}

/// Wave 6C R1 M4 / M2: [`resolve_spec_mode`] on the loaded model, run inside `load_model_under_lock` before
/// `promote_ready` / `acquire_device_lease` (a reject rolls back and never leaves `Ready`). `Standard` sessions
/// (including `Fixed(1)` and `Q38_FUSE=0`, M4a / m-M3) drop MTP; the MTP layer kept is gated for Wave 6C.
/// macOS-only: it reads the Metal `run` / `mtp` / `gdnw` / `hc2m16` modules (non-macOS builds are stubs).
#[cfg(target_os = "macos")]
pub(crate) fn resolve_open_spec(
    model: &crate::run::Model,
    mtp: Option<crate::mtp::Mtp>,
    width: SpecWidthPolicy,
) -> Result<(MetalSpecMode, Option<crate::mtp::Mtp>)> {
    let (k, mega) = (&model.k, model.k.mega.is_some());
    let can_mx_dc =
        !mega && k.fuse && k.gdn.as_ref().is_some_and(|g| g.0 == "fp32") && crate::gdnw::dc_on();
    let mode = resolve_spec_mode(
        mtp.is_some(),
        model.lmh.is_some(),
        can_mx_dc,
        mega,
        k.fuse,
        width,
    )?;
    let mtp = mtp.filter(|_| mode != MetalSpecMode::Standard);
    crate::hc2m16::w6c_mtp_gate(model.s.w6c_hc_pf, mtp.as_ref())?;
    Ok((mode, mtp))
}

#[cfg(test)]
mod tests {
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::Arc;

    use super::*;

    struct DropSentinel(Arc<AtomicBool>);
    impl Drop for DropSentinel {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    #[test]
    fn b1_m2_pending_cb_guard_drains_quarantines_and_invalidates_on_unwind() {
        // Case 1: Panic between cb_a.commit() and finish() while cb_a completes -> drained & invalidated.
        let mut health = DeviceHealthState::default();
        let mut retained = Vec::new();
        let mut drained = Vec::new();
        let res = catch_unwind(AssertUnwindSafe(|| {
            let mut guard = PendingCbGuard::new(
                &mut health,
                |&id: &usize| {
                    drained.push(id);
                    CbStatus::Completed
                },
                |id| retained.push(id),
                || {},
                30.0,
            );
            guard.push_committed(101);
            panic!("simulated gather panic after cb_a.commit()");
        }));
        assert!(res.is_err());
        assert_eq!(drained, vec![101]);
        assert!(retained.is_empty());
        assert!(!health.is_quarantined());
        assert!(health.is_session_invalid());
        assert!(health.ensure_session_valid().is_err());

        // Case 2: Panic after two commits where cb_a times out & cb_b fails -> drains BOTH without short-circuiting.
        let mut health2 = DeviceHealthState::default();
        let mut retained2 = Vec::new();
        let mut drained2 = Vec::new();
        let res2 = catch_unwind(AssertUnwindSafe(|| {
            let mut guard = PendingCbGuard::new(
                &mut health2,
                |&id: &usize| {
                    drained2.push(id);
                    if id == 202 {
                        CbStatus::TimedOut
                    } else {
                        CbStatus::GpuError
                    }
                },
                |id| retained2.push(id),
                || {},
                30.0,
            );
            guard.push_committed(202);
            guard.push_committed(203);
            panic!("simulated panic while cb_a timed out and cb_b errored");
        }));
        assert!(res2.is_err());
        assert_eq!(drained2, vec![202, 203]);
        assert_eq!(retained2, vec![202]);
        assert!(health2.is_quarantined());
        assert!(health2.is_session_invalid());
        assert!(health2.clear_session_on_reset().is_err());
    }

    #[test]
    fn b1_m_b1_reaper_keeps_owner_alive_and_recovers_from_poisoned_mutex() {
        let dropped = Arc::new(AtomicBool::new(false));
        let cb_state = Arc::new(AtomicUsize::new(0));
        let reaper = QuarantineReaper::new();

        {
            let owner = DropSentinel(Arc::clone(&dropped));
            let st = Arc::clone(&cb_state);
            reaper.defer_until_terminal(move || st.load(Ordering::SeqCst) != 0, owner);
        }
        assert!(!dropped.load(Ordering::SeqCst));
        assert_eq!(reaper.reap(), 1);
        cb_state.store(1, Ordering::SeqCst);
        assert_eq!(reaper.reap(), 0);
        assert!(dropped.load(Ordering::SeqCst));

        // M-B1: Poison the reaper mutex via a panicking closure, then verify recovery works cleanly.
        let armed = Arc::new(AtomicBool::new(false));
        let armed_cb = Arc::clone(&armed);
        reaper.defer_until_terminal(
            move || {
                if armed_cb.swap(false, Ordering::SeqCst) {
                    panic!("poison quarantine reaper mutex");
                }
                false
            },
            (),
        );
        armed.store(true, Ordering::SeqCst);
        assert!(catch_unwind(AssertUnwindSafe(|| reaper.reap())).is_err());
        assert!(reaper.holds.is_poisoned());

        // After poisoning, a new owner is tracked and cleanly dropped once terminal (never leaked).
        let dropped2 = Arc::new(AtomicBool::new(false));
        let cb2 = Arc::new(AtomicUsize::new(0));
        {
            let owner2 = DropSentinel(Arc::clone(&dropped2));
            let st2 = Arc::clone(&cb2);
            reaper.defer_until_terminal(move || st2.load(Ordering::SeqCst) != 0, owner2);
        }
        assert!(!dropped2.load(Ordering::SeqCst));
        cb2.store(1, Ordering::SeqCst);
        let _ = reaper.reap();
        assert!(dropped2.load(Ordering::SeqCst));
    }

    #[test]
    fn m1_m2_m4a_m3_gates_and_pre_mutation_context_check() {
        // M1 + M-M4a: Batched prefill requires fuse_enabled=true alongside FP32 GDN + pipeline.
        assert!(batched_prefill_supported(
            256,
            false,
            true,
            true,
            Some("fp32"),
            true
        ));
        assert!(!batched_prefill_supported(
            256,
            false,
            true,
            false,
            Some("fp32"),
            true
        ));
        assert!(!batched_prefill_supported(
            256,
            false,
            true,
            true,
            Some("fp16_weyl"),
            true
        ));
        assert!(!batched_prefill_supported(
            256, false, true, true, None, true
        ));
        assert!(!batched_prefill_supported(
            256,
            false,
            true,
            true,
            Some("fp32"),
            false
        ));
        // Astra R2 M2: every prerequisite has a named unmet reason (Wave 6A open rejects it as a conflict).
        let ok = (256, false, true, true, Some("fp32"), true);
        let unmet =
            |m, mega, ly, fuse, gdn, pipe| batched_prefill_unmet(m, mega, ly, fuse, gdn, pipe);
        assert_eq!(unmet(ok.0, ok.1, ok.2, ok.3, ok.4, ok.5), None);
        for (want, got) in [
            ("rows <= 1", unmet(1, false, true, true, ok.4, true)),
            ("Q38_MEGA", unmet(256, true, true, true, ok.4, true)),
            ("STQ prefill", unmet(256, false, false, true, ok.4, true)),
            ("Q38_FUSE=0", unmet(256, false, true, false, ok.4, true)),
            ("Q38_GDN", unmet(256, false, true, true, None, true)),
            ("pipeline", unmet(256, false, true, true, ok.4, false)),
        ] {
            assert!(got.is_some_and(|w| w.contains(want)), "{want}: {got:?}");
        }

        assert!(check_decode_context_fits(100, 100, 4096, 4160).is_ok());
        assert!(check_decode_context_fits(100, 4096, 4096, 4160).is_err());
        assert!(check_decode_context_fits(4159, 100, 4096, 4160).is_err());
        assert!(checked_elem_index(usize::MAX, 64, 4, "u32").is_err());
        assert!(checked_f32_slice_bytes(usize::MAX / 2, 1024, "lg").is_err());

        // M4a: Q38_FUSE=0 selects Standard under Auto and errors under Fixed(2).
        assert_eq!(
            resolve_spec_mode(true, true, false, false, false, SpecWidthPolicy::Auto).unwrap(),
            MetalSpecMode::Standard
        );
        assert!(
            resolve_spec_mode(true, true, false, false, false, SpecWidthPolicy::Fixed(2)).is_err()
        );
        assert_eq!(
            resolve_spec_mode(true, true, false, false, true, SpecWidthPolicy::Auto).unwrap(),
            MetalSpecMode::Mtp2Only
        );
        assert_eq!(
            resolve_spec_mode(true, true, false, false, true, SpecWidthPolicy::Fixed(2)).unwrap(),
            MetalSpecMode::Mtp2Only
        );
        assert!(
            resolve_spec_mode(true, true, false, false, true, SpecWidthPolicy::Fixed(3)).is_err()
        );
        // m-M3: Fixed(1) always disables MTP cleanly by selecting Standard.
        assert_eq!(
            resolve_spec_mode(true, true, true, false, true, SpecWidthPolicy::Fixed(1)).unwrap(),
            MetalSpecMode::Standard
        );
        assert_eq!(
            resolve_spec_mode(true, true, false, false, true, SpecWidthPolicy::Fixed(1)).unwrap(),
            MetalSpecMode::Standard
        );
    }
}
