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
#[cfg(target_os = "macos")]
mod ple_preflight;
#[cfg(all(test, target_os = "macos"))]
mod ple_preflight_tests;
#[cfg(all(test, target_os = "macos"))]
mod ple_schedule_tests;
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) mod prefill_auto;
pub(crate) mod prefix;
#[cfg(target_os = "macos")]
mod prefix_io;
#[cfg(target_os = "macos")]
pub(crate) mod rank2;
#[cfg(target_os = "macos")]
pub(crate) mod recipe_b_guards;
#[cfg(target_os = "macos")]
pub(crate) mod residency;
#[cfg(target_os = "macos")]
mod spec_exec;
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) mod spec_runtime;
#[cfg(target_os = "macos")]
mod spec_verify;
#[cfg(target_os = "macos")]
mod speculative_resolve;
#[cfg(target_os = "macos")]
mod step;
#[cfg(target_os = "macos")]
mod step_support;
#[cfg(target_os = "macos")]
mod store_preflight;

use std::env::VarError;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use erallm_runtime::{
    BackendDiagnostics, BackendFactory, BackendLoadSpec, Result, RuntimeError, StepDevice,
};

/// Default Metal KV capacity when `Q38_TMAX` is unset and no larger `--max-seq` is requested.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) const DEFAULT_METAL_TMAX: usize = 32_768;
/// Minimum Metal KV capacity supported by Metal shaders and indexer buffers.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) const MIN_METAL_TMAX: usize = 4_096;
/// Required KV capacity alignment multiple for Metal kernels.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) const METAL_TMAX_ALIGN: usize = 64;

/// Parse and validate a `Q38_TMAX` environment value (`>= 4096` and multiple of `64`).
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn parse_tmax_env_str(raw: &str) -> Result<usize> {
    let t = raw.parse::<usize>().map_err(|_| {
        RuntimeError::Config(format!(
            "invalid Q38_TMAX='{raw}': expected integer >= {MIN_METAL_TMAX}, multiple of {METAL_TMAX_ALIGN}"
        ))
    })?;
    if t < MIN_METAL_TMAX || !t.is_multiple_of(METAL_TMAX_ALIGN) {
        return Err(RuntimeError::Config(format!(
            "invalid Q38_TMAX={t}: expected >= {MIN_METAL_TMAX} and multiple of {METAL_TMAX_ALIGN}"
        )));
    }
    Ok(t)
}

/// Round a positive explicit `--max-seq` up to a valid Metal KV capacity (`>= 4096`, multiple of `64`).
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn round_up_tmax(requested: usize) -> Result<usize> {
    if requested == 0 {
        return Err(RuntimeError::InvalidInput(
            "Metal max_seq must be > 0, got 0".into(),
        ));
    }
    let aligned = requested
        .checked_next_multiple_of(METAL_TMAX_ALIGN)
        .ok_or_else(|| {
            RuntimeError::InvalidInput(format!("Metal max_seq={requested} overflows usize"))
        })?;
    let target = aligned.max(MIN_METAL_TMAX);
    if target.checked_add(METAL_TMAX_ALIGN).is_none() {
        return Err(RuntimeError::InvalidInput(format!(
            "Metal max_seq={requested} overflows nslot capacity"
        )));
    }
    Ok(target)
}

/// Initialize or validate a Metal `tmax` `OnceLock` against an explicit `--max-seq` request.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn configure_tmax_in(
    cell: &OnceLock<usize>,
    q38_tmax_env: std::result::Result<String, VarError>,
    requested: usize,
) -> Result<usize> {
    if requested == 0 {
        return Err(RuntimeError::InvalidInput(
            "Metal max_seq must be > 0, got 0".into(),
        ));
    }
    if let Some(&existing) = cell.get() {
        if requested > existing {
            return Err(RuntimeError::InvalidInput(format!(
                "requested --max-seq {requested} exceeds initialized Metal context capacity ({existing})"
            )));
        }
        return Ok(existing);
    }
    let target = match q38_tmax_env {
        Ok(raw) => {
            let env_tmax = parse_tmax_env_str(&raw)?;
            if requested > env_tmax {
                return Err(RuntimeError::InvalidInput(format!(
                    "requested --max-seq {requested} exceeds Q38_TMAX={env_tmax}"
                )));
            }
            env_tmax
        }
        Err(VarError::NotUnicode(_)) => {
            return Err(RuntimeError::Config(
                "invalid Q38_TMAX: non-UTF-8 value".into(),
            ));
        }
        Err(VarError::NotPresent) => {
            if requested > DEFAULT_METAL_TMAX {
                round_up_tmax(requested)?
            } else {
                DEFAULT_METAL_TMAX
            }
        }
    };
    let actual = *cell.get_or_init(|| target);
    if requested > actual {
        return Err(RuntimeError::InvalidInput(format!(
            "requested --max-seq {requested} exceeds initialized Metal context capacity ({actual})"
        )));
    }
    Ok(actual)
}

/// Side-effect-free preflight validation for explicit `--max-seq` before reading files or latching `tmax`.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn preflight_metal_max_seq(
    spec: &BackendLoadSpec,
    cached_tmax: Option<usize>,
    q38_tmax_env: std::result::Result<String, VarError>,
) -> Result<()> {
    if !spec.max_seq_explicit {
        return Ok(());
    }
    let requested = usize::try_from(spec.max_seq)
        .ok()
        .filter(|&v| v > 0)
        .ok_or_else(|| {
            RuntimeError::InvalidInput(format!("Metal max_seq must be > 0, got {}", spec.max_seq))
        })?;
    if let Some(existing) = cached_tmax {
        if requested > existing {
            return Err(RuntimeError::InvalidInput(format!(
                "requested --max-seq {requested} exceeds initialized Metal context capacity ({existing})"
            )));
        }
        return Ok(());
    }
    match q38_tmax_env {
        Ok(raw) => {
            let env_tmax = parse_tmax_env_str(&raw)?;
            if requested > env_tmax {
                return Err(RuntimeError::InvalidInput(format!(
                    "requested --max-seq {requested} exceeds Q38_TMAX={env_tmax}"
                )));
            }
        }
        Err(VarError::NotUnicode(_)) => {
            return Err(RuntimeError::Config(
                "invalid Q38_TMAX: non-UTF-8 value".into(),
            ));
        }
        Err(VarError::NotPresent) => {
            if requested > DEFAULT_METAL_TMAX {
                let _ = round_up_tmax(requested)?;
            }
        }
    }
    Ok(())
}

/// Resolve and latch Metal's effective context ceiling right before GPU engine allocation.
#[cfg(target_os = "macos")]
pub(crate) fn resolve_metal_max_context(spec: &BackendLoadSpec) -> Result<usize> {
    if spec.max_seq_explicit {
        let requested = usize::try_from(spec.max_seq)
            .ok()
            .filter(|&v| v > 0)
            .ok_or_else(|| {
                RuntimeError::InvalidInput(format!(
                    "Metal max_seq must be > 0, got {}",
                    spec.max_seq
                ))
            })?;
        let _ = crate::eng::configure_tmax(requested)?;
        Ok(requested)
    } else {
        Ok(crate::eng::tmax())
    }
}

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
