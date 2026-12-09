//! ADR-0003 Rank 2 macOS 15+ `MTLResidencySet` attached to the model command queue.
//!
//! `metal 0.33` has no `MTLResidencySet` bindings, so this uses the Objective-C runtime directly
//! and feature-detects at runtime: the `MTLResidencySetDescriptor` class must exist AND both
//! `-[MTLDevice newResidencySetWithDescriptor:error:]` and `-[MTLCommandQueue addResidencySet:]`
//! must respond, otherwise (macOS < 15, `ERALLM_METAL_RESIDENCY_SET=0`, or creation failure) no
//! set is created and behaviour is byte-identical to the baseline. Residency only changes memory
//! wiring, never kernel arithmetic (0-ULP).

use std::ptr::NonNull;

use metal::foreign_types::ForeignTypeRef;
use metal::objc::runtime::{Class, Object, BOOL, NO};
use metal::objc::{msg_send, sel, sel_impl};
use metal::{Buffer, CommandQueue, CommandQueueRef, DeviceRef, NSUInteger};

/// Owned residency set; `Drop` detaches it from the queue, ends residency, and releases it.
pub(crate) struct ResidencySet {
    set: NonNull<Object>,
    queue: CommandQueue,
    members: usize,
}

// SAFETY: the set is only messaged at creation (owning thread) and in `Drop` (unique owner);
// Metal residency-set objects are reference counted and safe to release from any thread.
unsafe impl Send for ResidencySet {}
// SAFETY: `&ResidencySet` exposes only the immutable `members` count; no Objective-C calls.
unsafe impl Sync for ResidencySet {}

/// Pure gate: attach only when enabled, the runtime supports residency sets, and members exist.
pub(crate) fn should_attach(enabled: bool, runtime_supported: bool, members: usize) -> bool {
    enabled && runtime_supported && members > 0
}

fn responds(obj: *mut Object, sel: metal::objc::runtime::Sel) -> bool {
    // SAFETY: `respondsToSelector:` is an `NSObject` protocol method on every Metal object.
    let r: BOOL = unsafe { msg_send![obj, respondsToSelector: sel] };
    r != NO
}

fn runtime_supported(dev: &DeviceRef, queue: &CommandQueueRef) -> bool {
    Class::get("MTLResidencySetDescriptor").is_some()
        && responds(
            dev.as_ptr().cast(),
            sel!(newResidencySetWithDescriptor:error:),
        )
        && responds(queue.as_ptr().cast(), sel!(addResidencySet:))
}

impl ResidencySet {
    /// Create, populate, `commit`, `requestResidency`, and attach a residency set to `queue`.
    /// Returns `None` (baseline behaviour) when disabled or unsupported.
    pub(crate) fn attach(
        dev: &DeviceRef,
        queue: &CommandQueueRef,
        bufs: &[&Buffer],
    ) -> Option<Self> {
        let enabled = super::rank2::residency_set_on();
        let supported = enabled && runtime_supported(dev, queue);
        if !should_attach(enabled, supported, bufs.len()) {
            return None;
        }
        metal::objc::rc::autoreleasepool(|| Self::create(dev, queue, bufs))
    }

    fn create(dev: &DeviceRef, queue: &CommandQueueRef, bufs: &[&Buffer]) -> Option<Self> {
        let cls = Class::get("MTLResidencySetDescriptor")?;
        // SAFETY: feature-detected above; every selector below exists on macOS 15+ and each
        // object is non-null before use. `new*` results are +1 and balanced by `release`.
        unsafe {
            let desc: *mut Object = msg_send![cls, new];
            let desc = NonNull::new(desc)?;
            let cap = bufs.len() as NSUInteger;
            let _: () = msg_send![desc.as_ptr(), setInitialCapacity: cap];
            let mut err: *mut Object = std::ptr::null_mut();
            let err_out: *mut *mut Object = &mut err;
            let raw: *mut Object = msg_send![dev.as_ptr().cast::<Object>(),
                newResidencySetWithDescriptor: desc.as_ptr() error: err_out];
            let _: () = msg_send![desc.as_ptr(), release];
            let set = NonNull::new(raw)?;
            for b in bufs {
                let alloc: *mut Object = b.as_ptr().cast();
                let _: () = msg_send![set.as_ptr(), addAllocation: alloc];
            }
            let _: () = msg_send![set.as_ptr(), commit];
            let _: () = msg_send![set.as_ptr(), requestResidency];
            let _: () = msg_send![queue.as_ptr().cast::<Object>(), addResidencySet: set.as_ptr()];
            Some(Self {
                set,
                queue: queue.to_owned(),
                members: bufs.len(),
            })
        }
    }

    /// Register late-allocated opt-in scratch buffers (e.g. Wave 6G-1, Wave 6I-1) before the session enters `Ready`.
    pub(crate) fn add_bufs(&mut self, bufs: &[&Buffer]) {
        if bufs.is_empty() {
            return;
        }
        metal::objc::rc::autoreleasepool(|| {
            // SAFETY: `self.set` is valid and idle during model open; every selector was validated in `create`.
            unsafe {
                for b in bufs {
                    let alloc: *mut Object = b.as_ptr().cast();
                    let _: () = msg_send![self.set.as_ptr(), addAllocation: alloc];
                }
                let _: () = msg_send![self.set.as_ptr(), commit];
                let _: () = msg_send![self.set.as_ptr(), requestResidency];
            }
        });
        self.members += bufs.len();
    }

    pub(crate) fn members(&self) -> usize {
        self.members
    }
}

impl Drop for ResidencySet {
    fn drop(&mut self) {
        let q: *mut Object = self.queue.as_ptr().cast();
        let set = self.set.as_ptr();
        // SAFETY: `set` is the +1 object created in `create`; detach before ending residency.
        // Model drop happens only after every CB drained (or after quarantine reaping).
        unsafe {
            let _: () = msg_send![q, removeResidencySet: set];
            let _: () = msg_send![set, endResidency];
            let _: () = msg_send![set, release];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rank2_residency_gate_requires_toggle_runtime_and_members() {
        assert!(should_attach(true, true, 1));
        assert!(!should_attach(false, true, 1));
        assert!(!should_attach(true, false, 1));
        assert!(!should_attach(true, true, 0));
    }

    #[test]
    fn rank2_residency_descriptor_class_probe_is_crash_free() {
        // 0-GPU: only probes the Objective-C class table (no device, no command queue).
        let present = Class::get("MTLResidencySetDescriptor").is_some();
        let _ = present;
    }
}
