//! Narrow [`erallm_runtime::StepDevice`] + [`erallm_runtime::BackendFactory`] adapter and 0-GPU
//! offline MSL audit hook for `erallm-metal`.

mod audit;
#[cfg(target_os = "macos")]
mod cb_wait;
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) mod guards;
#[cfg(target_os = "macos")]
pub(crate) mod open_guards;
#[cfg(target_os = "macos")]
pub(crate) mod open_ple_guards;
pub(crate) mod prefix;
#[cfg(target_os = "macos")]
mod prefix_io;
#[cfg(target_os = "macos")]
pub(crate) mod rank2;
#[cfg(target_os = "macos")]
pub(crate) mod residency;
#[cfg(target_os = "macos")]
mod spec_exec;
pub(crate) mod spec_runtime;
#[cfg(target_os = "macos")]
mod spec_verify;
#[cfg(target_os = "macos")]
mod speculative_resolve;
#[cfg(target_os = "macos")]
mod step;
#[cfg(target_os = "macos")]
mod step_support;

use std::path::{Path, PathBuf};

use erallm_runtime::{
    BackendDiagnostics, BackendFactory, BackendLoadSpec, Result, RuntimeError, StepDevice,
};

pub use audit::{dump_msl_for_audit, dump_stq_msl_for_audit, DumpedMslFile};
pub use erallm_runtime::DEFAULT_PREFILL_M;
#[cfg(target_os = "macos")]
pub use step::MetalStepDevice;

/// Check whether a full `mm`-token (`2..=6`) Metal speculative step fits within `(tmax, nslot)`
/// including worst-case draft lookahead writes (`toks[pos + mm + 2]`, `ctl[c_val + 1]`,
/// and `mt.encode_st` at `pb + mm` with `m = 1`).
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn mtp_step_fits(
    c_val: usize,
    pos: usize,
    pbc: usize,
    mm: usize,
    tmax: usize,
    nslot: usize,
) -> bool {
    let hi = pos.max(pbc);
    (2..=6).contains(&mm)
        && c_val.checked_add(2).is_some_and(|v| v <= nslot)
        && pos.checked_add(mm + 2).is_some_and(|v| v <= nslot)
        && hi.checked_add(mm + 2).is_some_and(|v| v <= tmax)
}

/// Largest speculative verify width in `1..=6` that fits `(c_val, pos, tmax, nslot)`.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn max_spec_width(c_val: usize, pos: usize, tmax: usize, nslot: usize) -> usize {
    for mm in (2..=6).rev() {
        if mtp_step_fits(c_val, pos, pos, mm, tmax, nslot) {
            return mm;
        }
    }
    1
}

struct MetalBackendFactory;

impl BackendFactory for MetalBackendFactory {
    fn id(&self) -> &'static str {
        "metal"
    }

    fn priority(&self) -> u8 {
        100
    }

    fn is_available(&self) -> bool {
        cfg!(target_os = "macos")
    }

    fn open(&self, spec: &BackendLoadSpec) -> Result<Box<dyn StepDevice>> {
        #[cfg(target_os = "macos")]
        {
            Ok(Box::new(MetalStepDevice::open(spec)?))
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = spec;
            Err(RuntimeError::BackendUnavailable {
                backend: "metal".into(),
                reason: "erallm-metal requires macOS with Apple Silicon Metal".into(),
            })
        }
    }

    fn diagnose(&self) -> BackendDiagnostics {
        let mut diag = BackendDiagnostics::default();
        diag.details
            .insert("prefill_m_max".into(), prefill_m_max().to_string());
        diag.details
            .insert("hc2mma_m1".into(), hc2mma_m1_enabled().to_string());
        diag
    }

    fn audit_artifacts(&self, arch: &str, out_dir: &Path) -> Result<Vec<PathBuf>> {
        let dumped = dump_msl_for_audit(arch, out_dir)?;
        Ok(dumped.into_iter().map(|f| f.path).collect())
    }

    fn audit_named_artifact(&self, name: &str, arch: &str) -> Result<String> {
        if name == "stq" {
            dump_stq_msl_for_audit(arch)
        } else {
            Err(RuntimeError::InvalidInput(format!(
                "metal backend has no offline audit artifact named '{name}'"
            )))
        }
    }
}

/// Construct the pluggable [`BackendFactory`] for `erallm-metal`.
pub fn factory() -> Box<dyn BackendFactory> {
    Box::new(MetalBackendFactory)
}

/// Return whether the `Q38_HC2MMA_M1` experimental scalar M=1 HC2 path is enabled (default `false`).
pub fn hc2mma_m1_enabled() -> bool {
    #[cfg(target_os = "macos")]
    {
        crate::eng::hc2mma_m1_on()
    }
    #[cfg(not(target_os = "macos"))]
    {
        false
    }
}

/// Return the Metal prefill chunk ceiling (`PREFILL_M_MAX = 4096` on macOS via opt-in `ERALLM_METAL_PREFILL_M`;
/// the default chunk stays `DEFAULT_PREFILL_M = 256`).
pub fn prefill_m_max() -> usize {
    #[cfg(target_os = "macos")]
    {
        crate::prefill::PREFILL_M_MAX
    }
    #[cfg(not(target_os = "macos"))]
    {
        DEFAULT_PREFILL_M
    }
}
