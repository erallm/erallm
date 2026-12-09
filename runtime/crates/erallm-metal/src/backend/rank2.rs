//! ADR-0003 Rank 2 (0-ULP host scheduling & residency) opt-in toggles and single-CB planning.
//!
//! Per ADR-0003 Gate 5, every toggle defaults OFF (`0`) until quiet M4 Max ABBA + 0-ULP parity +
//! `MTL_SHADER_VALIDATION=1` qualification is recorded. Setting any toggle to `1` / `true` / `on`
//! enables that path for interleaved ABBA testing. Values are read once per process.
//!
//! | env                           | default | `1` enables                                      |
//! |-------------------------------|---------|--------------------------------------------------|
//! | `ERALLM_METAL_SINGLE_CB`      | `0`     | 1-CB trunk for RAM-resident `Q4PLES1`            |
//! | `ERALLM_METAL_EVENT_WAIT`     | `0`     | `addCompletedHandler:` + bounded `Condvar` wait  |
//! | `ERALLM_METAL_UNTRACKED`      | `0`     | untracked immutable weight arenas                |
//! | `ERALLM_METAL_RESIDENCY_SET`  | `0`     | queue-attached macOS 15+ `MTLResidencySet`       |
//!
//! `Q38_CONC` (concurrent compute encoders) stays default OFF; see `q38c/eng/sync_prof.rs`.

use std::sync::OnceLock;

use erallm_runtime::Result;
use metal::{ComputeCommandEncoderRef, MTLResourceOptions};

use super::spec_exec::{new_cb_guard, CbSink};

pub(crate) const SINGLE_CB_ENV: &str = "ERALLM_METAL_SINGLE_CB";
pub(crate) const EVENT_WAIT_ENV: &str = "ERALLM_METAL_EVENT_WAIT";
pub(crate) const UNTRACKED_ENV: &str = "ERALLM_METAL_UNTRACKED";
pub(crate) const RESIDENCY_SET_ENV: &str = "ERALLM_METAL_RESIDENCY_SET";

/// Opt-in toggle parse (ADR-0003 Gate 5): default OFF until M4 silicon qualification;
/// explicit `1` / `true` / `on` (case-insensitive, whitespace-trimmed) enables.
pub(crate) fn flag_default_off(raw: Option<&str>) -> bool {
    raw.map(str::trim)
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on"))
}

fn cached_flag(cell: &'static OnceLock<bool>, key: &str) -> bool {
    *cell.get_or_init(|| flag_default_off(std::env::var(key).ok().as_deref()))
}

pub(crate) fn single_cb_on() -> bool {
    static F: OnceLock<bool> = OnceLock::new();
    cached_flag(&F, SINGLE_CB_ENV)
}

pub(crate) fn event_wait_on() -> bool {
    static F: OnceLock<bool> = OnceLock::new();
    cached_flag(&F, EVENT_WAIT_ENV)
}

pub(crate) fn untracked_weights_on() -> bool {
    static F: OnceLock<bool> = OnceLock::new();
    cached_flag(&F, UNTRACKED_ENV)
}

pub(crate) fn residency_set_on() -> bool {
    static F: OnceLock<bool> = OnceLock::new();
    cached_flag(&F, RESIDENCY_SET_ENV)
}

/// Resource options for immutable (CPU-filled at load, never GPU-written after load) weight arenas.
pub(crate) fn weight_arena_options(untracked: bool) -> MTLResourceOptions {
    if untracked {
        MTLResourceOptions::StorageModeShared | MTLResourceOptions::HazardTrackingModeUntracked
    } else {
        MTLResourceOptions::StorageModeShared
    }
}

/// Trunk command-buffer schedule for one decode / verify step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TrunkCbPlan {
    /// CPU PLE gather first, then ONE CB (`encode_a` + `encode_b` encoders), one commit, one wait.
    Single,
    /// Legacy: `cb_a` (embed + layer 0) committed, CPU gather overlapped, then `cb_b`.
    Split,
}

/// Single-CB only when enabled AND the PLE gather is RAM-resident `Q4PLES1` (64 B of row IDs,
/// zero SSD I/O). mmap / BF16 `pread` / NGL / SlackTier gathers keep the overlapping 2-CB split.
pub(crate) fn plan_trunk_cbs(single_cb_enabled: bool, ple_ram_resident: bool) -> TrunkCbPlan {
    if single_cb_enabled && ple_ram_resident {
        TrunkCbPlan::Single
    } else {
        TrunkCbPlan::Split
    }
}

pub(crate) fn model_trunk_plan(_model: &crate::run::Model) -> TrunkCbPlan {
    plan_trunk_cbs(single_cb_on(), true)
}

/// Execute one trunk step under `plan`. Both plans encode the identical dispatch sequence on two
/// serial compute encoders and write the identical `s.stage` bytes before any layer that reads
/// them (layer 0 is PLE-free and `gather` only writes staging slots `pos..pos+w`), so `Single`
/// and `Split` are 0-ULP equivalent. Every committed CB is recorded in the unwind-safe
/// `PendingCbGuard` immediately at commit time and always drained (B1/M2).
pub(crate) fn run_trunk_plan<A, G, B>(
    model: &crate::run::Model,
    plan: TrunkCbPlan,
    sink: &mut CbSink<'_>,
    encode_a: A,
    gather: G,
    encode_b: B,
) -> Result<()>
where
    A: FnOnce(&ComputeCommandEncoderRef),
    G: FnOnce(),
    B: FnOnce(&ComputeCommandEncoderRef),
{
    use super::cb_wait::commit_tracked;
    let mut gpu_res = Ok(());
    metal::objc::rc::autoreleasepool(|| {
        let mut guard = new_cb_guard(sink);
        match plan {
            TrunkCbPlan::Single => {
                gather();
                let cb = model.q.new_command_buffer();
                let ea = crate::eng::step_encoder(cb);
                encode_a(ea);
                ea.end_encoding();
                let eb = crate::eng::step_encoder(cb);
                encode_b(eb);
                eb.end_encoding();
                guard.push_committed(commit_tracked(cb));
            }
            TrunkCbPlan::Split => {
                let cb_a = model.q.new_command_buffer();
                let ea = crate::eng::step_encoder(cb_a);
                encode_a(ea);
                ea.end_encoding();
                // B1/M2: record cb_a at commit time before CPU PLE gather / cb_b encode.
                guard.push_committed(commit_tracked(cb_a));
                gather();
                let cb_b = model.q.new_command_buffer();
                let eb = crate::eng::step_encoder(cb_b);
                encode_b(eb);
                eb.end_encoding();
                guard.push_committed(commit_tracked(cb_b));
            }
        }
        gpu_res = guard.finish();
    });
    gpu_res
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rank2_toggle_parse_default_off_opt_in_enables() {
        assert!(!flag_default_off(None));
        assert!(!flag_default_off(Some("")));
        assert!(!flag_default_off(Some("0")));
        assert!(!flag_default_off(Some("false")));
        assert!(!flag_default_off(Some("off")));
        assert!(!flag_default_off(Some("2")));
        assert!(flag_default_off(Some("1")));
        assert!(flag_default_off(Some(" 1 ")));
        assert!(flag_default_off(Some("true")));
        assert!(flag_default_off(Some("TRUE")));
        assert!(flag_default_off(Some("on")));
    }

    #[test]
    fn rank2_single_cb_plan_requires_toggle_and_ram_resident_ple() {
        assert_eq!(plan_trunk_cbs(true, true), TrunkCbPlan::Single);
        assert_eq!(plan_trunk_cbs(false, true), TrunkCbPlan::Split);
        assert_eq!(plan_trunk_cbs(true, false), TrunkCbPlan::Split);
        assert_eq!(plan_trunk_cbs(false, false), TrunkCbPlan::Split);
    }

    #[test]
    fn rank2_weight_arena_options_untracked_toggle() {
        let on = weight_arena_options(true);
        let off = weight_arena_options(false);
        assert!(on.contains(MTLResourceOptions::HazardTrackingModeUntracked));
        assert!(on.contains(MTLResourceOptions::StorageModeShared));
        assert_eq!(off, MTLResourceOptions::StorageModeShared);
        assert!(!off.contains(MTLResourceOptions::HazardTrackingModeUntracked));
    }

    #[test]
    fn rank2_env_names_are_stable() {
        assert_eq!(SINGLE_CB_ENV, "ERALLM_METAL_SINGLE_CB");
        assert_eq!(EVENT_WAIT_ENV, "ERALLM_METAL_EVENT_WAIT");
        assert_eq!(UNTRACKED_ENV, "ERALLM_METAL_UNTRACKED");
        assert_eq!(RESIDENCY_SET_ENV, "ERALLM_METAL_RESIDENCY_SET");
    }
}
