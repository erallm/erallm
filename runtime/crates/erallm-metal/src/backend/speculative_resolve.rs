//! Metal binding of the shared `--speculative` resolution rule
//! ([`erallm_runtime::resolve_speculative`]): MTP availability comes from the **Manifest**
//! before load and from the loaded kernels (fusion / megakernel) after load.

use erallm_runtime::{
    resolve_speculative, BackendLoadSpec, CheckpointConfig, MtpAvailability,
    ResolvedSpeculativeConfig, Result,
};

use super::spec_runtime::MetalSpecEnvConfig;

/// Resolve the requested mode before load (MTP availability = MTP head present).
pub(crate) fn resolve_metal_speculative(
    spec: &BackendLoadSpec,
    checkpoint: &CheckpointConfig,
    mut env_cfg: MetalSpecEnvConfig,
) -> Result<ResolvedSpeculativeConfig> {
    if !spec.prefix_cache {
        env_cfg.enable_prefix_cache = false;
    }
    resolve_speculative(
        spec.speculative,
        spec.num_speculative_tokens,
        &MtpAvailability::from_checkpoint(checkpoint),
        env_cfg,
    )
}

/// Reconcile with the loaded session: the kernel configuration (fusion off, megakernel,
/// standard spec mode) can drop a wanted MTP head.
pub(crate) fn finalize_metal_speculative(
    resolved: ResolvedSpeculativeConfig,
    mtp_loaded: bool,
) -> Result<ResolvedSpeculativeConfig> {
    resolved.reconcile_mtp_loaded(
        mtp_loaded,
        "the Metal kernel configuration cannot run the MTP head (fusion disabled or megakernel active)",
    )
}
