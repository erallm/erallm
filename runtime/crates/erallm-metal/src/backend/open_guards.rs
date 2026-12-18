//! Cross-platform 0-GPU checkpoint-open guards for `erallm-metal`:
//! full kernel-relevant `ModelCfg` process-global profile & failed-init tracking (B2/M-B2),
//! overlay-aware BF16 affine `lm_head` shape/dtype validation (B3/M-B3a/M-B3b),
//! stage & vocab capacity validation, and pre-load MTP gating (M-mM3).

use std::collections::BTreeMap;
use std::path::PathBuf;

use erallm_runtime::{Result, RuntimeError};

use super::guards::checked_f32_slice_bytes;
use super::open_ple_guards::{
    detect_expert_f3_flags, validate_load_threads_env, validate_overlay_selectors,
    validate_ple_backend_env, validate_s4d_as_env, validate_tmax_env, OverlayPlan, ParsedMoeMix,
};
use super::spec_runtime::SpecWidthPolicy;

/// Bit-exact RoPE kernel configuration mirrored from `ModelCfg.rope` for process-global equality (M-B2).
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RopeProfile {
    Default {
        theta_bits: u64,
        rot_dim: usize,
    },
    Yarn {
        theta_bits: u64,
        rot_dim: usize,
        factor_bits: u64,
        original_max_position_embeddings: usize,
        beta_fast_bits: u64,
        beta_slow_bits: u64,
        mscale_bits: u64,
    },
}

/// Complete kernel-relevant architectural geometry mirrored from `q38c::model_cfg::ModelCfg` (M-B2).
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct KernelModelProfile {
    pub model_type: String,
    pub nl: usize,
    pub d: usize,
    pub hc: usize,
    pub hc_lr: usize,
    pub ne: usize,
    pub topk: usize,
    pub inter: usize,
    pub sh_inter: usize,
    pub gdn_kh: usize,
    pub gdn_vh: usize,
    pub gdn_kd: usize,
    pub gdn_vd_head: usize,
    pub gdn_conv_k: usize,
    pub qsa_qh: usize,
    pub qsa_kvh: usize,
    pub qsa_hd: usize,
    pub qsa_rot: usize,
    pub full_attn_interval: usize,
    pub idx_nh: usize,
    pub idx_kvh: usize,
    pub idx_hd: usize,
    pub idx_cr: usize,
    pub idx_budget: usize,
    pub ple_dim: usize,
    pub ple_heads: usize,
    pub ple_head_dim: usize,
    pub ple_conv_k: usize,
    pub ple_layer_ids: Vec<usize>,
    pub vocab: usize,
    pub rms_norm_eps_bits: u32,
    /// `NORM_OFF` baked into the compiled norm kernels (`architecture.topology.norm_convention`).
    pub norm_zero_centred: bool,
    pub max_pos: usize,
    pub rope: RopeProfile,
    /// Compiled probit routing (`tau` bits, `mode` tag, `taper_lo` bits, per-layer `sigma_l` bits); `None` = hard top-K.
    pub probit: Option<(u32, u8, Option<u32>, Vec<u32>)>,
}

#[cfg(target_os = "macos")]
impl RopeProfile {
    pub(crate) fn from_rope_config(rope: &crate::stq::RopeConfig) -> Self {
        match *rope {
            crate::stq::RopeConfig::Default { theta, rot_dim } => Self::Default {
                theta_bits: theta.to_bits(),
                rot_dim,
            },
            crate::stq::RopeConfig::Yarn {
                theta,
                rot_dim,
                factor,
                original_max_position_embeddings,
                beta_fast,
                beta_slow,
                mscale,
            } => Self::Yarn {
                theta_bits: theta.to_bits(),
                rot_dim,
                factor_bits: factor.to_bits(),
                original_max_position_embeddings,
                beta_fast_bits: beta_fast.to_bits(),
                beta_slow_bits: beta_slow.to_bits(),
                mscale_bits: mscale.to_bits(),
            },
        }
    }

    pub(crate) fn to_rope_config(self) -> crate::stq::RopeConfig {
        match self {
            Self::Default {
                theta_bits,
                rot_dim,
            } => crate::stq::RopeConfig::Default {
                theta: f64::from_bits(theta_bits),
                rot_dim,
            },
            Self::Yarn {
                theta_bits,
                rot_dim,
                factor_bits,
                original_max_position_embeddings,
                beta_fast_bits,
                beta_slow_bits,
                mscale_bits,
            } => crate::stq::RopeConfig::Yarn {
                theta: f64::from_bits(theta_bits),
                rot_dim,
                factor: f64::from_bits(factor_bits),
                original_max_position_embeddings,
                beta_fast: f64::from_bits(beta_fast_bits),
                beta_slow: f64::from_bits(beta_slow_bits),
                mscale: f64::from_bits(mscale_bits),
            },
        }
    }
}

#[cfg(target_os = "macos")]
impl KernelModelProfile {
    pub(crate) fn from_model_cfg(c: &crate::model_cfg::ModelCfg) -> Self {
        let rope = RopeProfile::from_rope_config(&c.rope);
        Self {
            model_type: c.model_type.clone(),
            nl: c.nl,
            d: c.d,
            hc: c.hc,
            hc_lr: c.hc_lr,
            ne: c.ne,
            topk: c.topk,
            inter: c.inter,
            sh_inter: c.sh_inter,
            gdn_kh: c.gdn_kh,
            gdn_vh: c.gdn_vh,
            gdn_kd: c.gdn_kd,
            gdn_vd_head: c.gdn_vd_head,
            gdn_conv_k: c.gdn_conv_k,
            qsa_qh: c.qsa_qh,
            qsa_kvh: c.qsa_kvh,
            qsa_hd: c.qsa_hd,
            qsa_rot: c.qsa_rot,
            full_attn_interval: c.full_attn_interval,
            idx_nh: c.idx_nh,
            idx_kvh: c.idx_kvh,
            idx_hd: c.idx_hd,
            idx_cr: c.idx_cr,
            idx_budget: c.idx_budget,
            ple_dim: c.ple_dim,
            ple_heads: c.ple_heads,
            ple_head_dim: c.ple_head_dim,
            ple_conv_k: c.ple_conv_k,
            ple_layer_ids: c.ple_layer_ids.clone(),
            vocab: c.vocab,
            rms_norm_eps_bits: c.eps.to_bits(),
            norm_zero_centred: c.norm_zero_centred,
            max_pos: c.max_pos,
            rope,
            probit: c.probit.as_ref().map(|p| {
                (
                    p.tau.to_bits(),
                    p.mode.tag(),
                    p.taper_lo.map(f32::to_bits),
                    p.sigmas.iter().map(|x| x.to_bits()).collect(),
                )
            }),
        }
    }
}

/// Complete locked process-global Metal profile covering full `ModelCfg`, STQ, PLE format,
/// and `q38c` `OnceLock`-cached `Q38_MOE_MIX` / expert F3 format flags (B2/M-B2/R6-B1).
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ProcessGlobalMetalProfile {
    pub model: KernelModelProfile,
    pub emb_bits: usize,
    pub stq_on: bool,
    pub q4ples1_present: bool,
    pub ple_bf16_present: bool,
    pub ple_weight_scale_bits: u32,
    pub moe_mix: Option<ParsedMoeMix>,
    pub expert_f3_flags: [bool; 4],
}

/// Process-wide Metal initialization state tracking offline audit export, failed/incomplete
/// global mutation, and ready state (B2/R7-B1/R8-B1).
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) enum ProcessProfileState {
    #[default]
    Uninitialized,
    /// `dump_msl_for_audit` initialized one-way `q38c` shader globals (`global_cfg`, `NE`,
    /// `ROPE`, `tmax`, `moe_mix`, `pe_man`, `f3_fmt`). Isolated from live `MetalStepDevice::open`
    /// and further exports in the same process.
    AuditExported,
    /// `run::load_model` was entered (one-way `q38c` globals may be mutated) before open finished.
    MutatedIncomplete(ProcessGlobalMetalProfile),
    /// Full open + stage capacity + vocab validation succeeded.
    Ready(ProcessGlobalMetalProfile),
}

#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
impl ProcessProfileState {
    /// Reject any incompatible open BEFORE mutating globals or calling `run::load_model` (B2/R7-B1).
    pub(crate) fn verify_compat(&self, incoming: &ProcessGlobalMetalProfile) -> Result<()> {
        match self {
            Self::Uninitialized => Ok(()),
            Self::AuditExported => Err(RuntimeError::Config(
                "cannot open MetalStepDevice in a process after dump_msl_for_audit initialized q38c shader globals; run offline MSL export in a separate process".into(),
            )),
            Self::MutatedIncomplete(prev) if prev != incoming => Err(RuntimeError::Config(format!(
                "Metal process-global profile mismatch after incomplete prior open: locked={prev:?}, requested={incoming:?}"
            ))),
            Self::Ready(prev) if prev != incoming => Err(RuntimeError::Config(format!(
                "Metal process-global profile mismatch: locked={prev:?}, requested={incoming:?}"
            ))),
            Self::MutatedIncomplete(_) | Self::Ready(_) => Ok(()),
        }
    }

    /// Claim the process strictly for one offline `dump_msl_for_audit` run (R7-B1/R8-B1).
    /// Fails if a prior export or device open has already mutated `q38c` one-way globals.
    pub(crate) fn begin_audit_export(&mut self) -> Result<()> {
        match self {
            Self::Uninitialized => {
                *self = Self::AuditExported;
                Ok(())
            }
            Self::AuditExported => Err(RuntimeError::Config(
                "dump_msl_for_audit already initialized q38c shader globals in this process; run each export in a separate process".into(),
            )),
            Self::MutatedIncomplete(_) | Self::Ready(_) => Err(RuntimeError::Config(
                "cannot run dump_msl_for_audit in a process that already opened a Metal device"
                    .into(),
            )),
        }
    }

    /// Record right before entering `run::load_model` that one-way globals are about to be mutated (B2).
    pub(crate) fn mark_entering_load(&mut self, incoming: &ProcessGlobalMetalProfile) {
        if matches!(self, Self::Uninitialized) {
            *self = Self::MutatedIncomplete(incoming.clone());
        }
    }

    /// Reconcile `MutatedIncomplete` with the actual `q38c::moe_frt::moe_mix()` `OnceLock` value
    /// if an external manifest swap occurred between preflight and `q38c` initialization (R8-B1).
    pub(crate) fn sync_actual_moe_mix(&mut self, actual_mix: Option<ParsedMoeMix>) {
        if let Self::MutatedIncomplete(prev) = self {
            prev.moe_mix = actual_mix;
        }
    }

    /// Return the locked ready profile when state is `Ready` (used to restore mutable `q38c`
    /// globals if a sequential reopen fails or mismatches after device drop, R10-M2).
    pub(crate) fn ready_profile(&self) -> Option<&ProcessGlobalMetalProfile> {
        match self {
            Self::Ready(prev) => Some(prev),
            _ => None,
        }
    }

    /// Reconcile `MutatedIncomplete` with live `q38c` globals if `load_model` panicked after
    /// partially mutating process globals (R10-M1).
    pub(crate) fn reconcile_on_load_panic(&mut self, actual: ProcessGlobalMetalProfile) {
        if let Self::MutatedIncomplete(prev) = self {
            *prev = actual;
        }
    }

    /// Reconcile `MutatedIncomplete` with the full live `q38c` globals installed during
    /// `run::load_model` (`global_cfg`, `rope_cfg`, `stq_on`, `ple_*`, `moe_mix`, `f3`) BEFORE
    /// admitting the device or promoting to `Ready` (R9-M1).
    pub(crate) fn reconcile_loaded_profile(
        &mut self,
        expected: &ProcessGlobalMetalProfile,
        actual: ProcessGlobalMetalProfile,
    ) -> Result<ProcessGlobalMetalProfile> {
        if let Self::MutatedIncomplete(prev) = self {
            *prev = actual.clone();
        }
        if &actual != expected {
            return Err(RuntimeError::Config(format!(
                "Metal process-global profile changed between preflight and q38c load: expected={expected:?}, actual={actual:?}"
            )));
        }
        Ok(actual)
    }

    /// Promote to `Ready` ONLY AFTER `load_model`, optional `Mtp::new`, and stage validation pass (B2).
    pub(crate) fn promote_ready(&mut self, incoming: ProcessGlobalMetalProfile) {
        *self = Self::Ready(incoming);
    }
}

/// Process-wide Metal lock state combining `ProcessProfileState` with live-device lease tracking
/// so a second open can never mutate `q38c` globals while an active/quarantined device exists (R10-M2).
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ProcessMetalLockState {
    pub profile: ProcessProfileState,
    pub active_devices: usize,
}

#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
impl ProcessMetalLockState {
    pub(crate) const fn new() -> Self {
        Self {
            profile: ProcessProfileState::Uninitialized,
            active_devices: 0,
        }
    }

    pub(crate) fn ensure_no_active_device(&self) -> Result<()> {
        if self.active_devices > 0 {
            return Err(RuntimeError::Config(format!(
                "an active MetalStepDevice ({} live/quarantined) already owns q38c process-global state; drop it before reopening",
                self.active_devices
            )));
        }
        Ok(())
    }

    pub(crate) fn acquire_device_lease(&mut self) {
        self.active_devices += 1;
    }

    pub(crate) fn release_device_lease(&mut self) {
        self.active_devices = self.active_devices.saturating_sub(1);
    }
}

/// Decide whether `Mtp::new` should be called at device open (M-mM3).
///
/// Skips `Mtp::new` completely when `Fixed(1)` is selected or when kernel fusion is disabled
/// (or megakernel is active), avoiding both wasted allocation and missing-MTP open failures.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn should_load_mtp(
    spec_mtp: bool,
    width_policy: SpecWidthPolicy,
    fuse_enabled: bool,
    has_mega: bool,
) -> bool {
    spec_mtp && fuse_enabled && !has_mega && width_policy != SpecWidthPolicy::Fixed(1)
}

/// Validate allocated `s.stage` byte capacity against `nslot * ng.slot_bytes()` (B2).
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn validate_stage_capacity(
    stage_bytes: usize,
    nslot: usize,
    slot_bytes: usize,
) -> Result<()> {
    let need = nslot.checked_mul(slot_bytes).ok_or_else(|| {
        RuntimeError::Format(format!(
            "Metal PLE stage capacity overflow (nslot={nslot}, slot_bytes={slot_bytes})"
        ))
    })?;
    if stage_bytes < need {
        return Err(RuntimeError::Format(format!(
            "Metal PLE stage buffer too small: allocated {stage_bytes}B < required {need}B (nslot={nslot}, slot_bytes={slot_bytes})"
        )));
    }
    Ok(())
}

/// Safetensors descriptor slice used for pre-load shape & dtype validation (B3/M-B3a/M-B3b).
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TensorShapeDesc<'a> {
    pub dtype: &'a str,
    pub shape: &'a [usize],
    pub byte_len: usize,
}

/// Resolve the effective tensor descriptor using `Loader::src` precedence (`Q38_DENSE4` ->
/// `Q38_DENSE3` -> base shards), matching `q38c/eng/loader.rs:31-55` (M-B3b).
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn resolve_effective_tensor<'a, M>(
    name: &str,
    overlays: &[&'a M],
    base: &'a M,
    get: impl Fn(&'a M, &str) -> Option<TensorShapeDesc<'a>>,
) -> Option<TensorShapeDesc<'a>> {
    for &ov in overlays {
        if let Some(desc) = get(ov, name) {
            return Some(desc);
        }
    }
    get(base, name)
}

/// Validate head tensor presence & affine BF16 shapes matching `Loader::has_stq` (base-store
/// membership selects STQ vs affine; overlays override individual affine tensors).
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn validate_effective_lm_head<'a, M>(
    base: &'a M,
    overlays: &[&'a M],
    vocab: usize,
    hidden_size: usize,
    label: &str,
    get: impl Fn(&'a M, &str) -> Option<TensorShapeDesc<'a>> + Copy,
) -> Result<()> {
    let has_embed = resolve_effective_tensor(
        "language_model.model.embed_tokens.weight",
        overlays,
        base,
        get,
    )
    .is_some();
    // `Loader::has_stq` (`loader_stq.rs:35`) inspects ONLY the base store, never overlays.
    let base_has_stq_lm = get(base, "language_model.lm_head.trellis").is_some();
    let has_aff_lm =
        resolve_effective_tensor("language_model.lm_head.weight", overlays, base, get).is_some();
    if !has_embed || (!base_has_stq_lm && !has_aff_lm) {
        return Err(RuntimeError::Format(format!(
            "{label}: incomplete checkpoint (embed_tokens={has_embed}, lm_head={})",
            base_has_stq_lm || has_aff_lm
        )));
    }
    if !base_has_stq_lm {
        let req = |name: &str| {
            resolve_effective_tensor(name, overlays, base, get).ok_or_else(|| {
                RuntimeError::Format(format!(
                    "{label}: missing or invalid required tensor '{name}'"
                ))
            })
        };
        let w = req("language_model.lm_head.weight")?;
        let s = req("language_model.lm_head.scales")?;
        let b = req("language_model.lm_head.biases")?;
        validate_affine_lm_head_shapes(vocab, hidden_size, w, s, b)?;
    }
    Ok(())
}

/// Fallible preflight parser for `Q38_OV_LAYERS`, `Q38_E8P_CFG`, `Q38_S4D_AS`, `Q38_MOE_MIX`,
/// `Q38_MIX_DIRS`, `Q38_DENSE4`, `Q38_DENSE3`, and `[e8p, e8p4, e8p5, s4d]` format compatibility.
/// Rejects malformed/conflicting selectors and blank overlay paths BEFORE `moe_mix()` or `Loader`
/// can panic or mutate process globals.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn resolve_overlay_plan_from_lookup<F, R, D>(
    get_env: F,
    read_file: R,
    dir_has_suffix: D,
) -> Result<OverlayPlan>
where
    F: Fn(&str) -> Option<String>,
    R: Fn(&str) -> std::io::Result<Vec<u8>>,
    D: Fn(&str, &str) -> bool,
{
    validate_overlay_selectors(&get_env)?;
    validate_tmax_env(&get_env)?;
    validate_load_threads_env(&get_env)?;
    validate_ple_backend_env(&get_env)?;
    let mut dense4_dir = None;
    if let Some(d4) = get_env("Q38_DENSE4") {
        if d4.trim().is_empty() {
            return Err(RuntimeError::Config("Q38_DENSE4 must not be empty".into()));
        }
        if d4 != "rtn" {
            dense4_dir = Some(PathBuf::from(d4));
        }
    }
    let moe_mix = parse_moe_mix_env(&get_env, &read_file)?;
    let mut dense3_dir = None;
    if let Some(d3) = get_env("Q38_DENSE3") {
        if moe_mix.is_some() {
            return Err(RuntimeError::Config(
                "Q38_MOE_MIX and Q38_DENSE3 are mutually exclusive".into(),
            ));
        }
        if d3.trim().is_empty() {
            return Err(RuntimeError::Config("Q38_DENSE3 must not be empty".into()));
        }
        dense3_dir = Some(PathBuf::from(d3));
    }
    let expert_f3_flags = detect_expert_f3_flags(&get_env, &dir_has_suffix);
    if moe_mix.is_some() || dense3_dir.is_some() {
        // R6 M2: `q38c::moe_frt::f3_fmt()` asserts at most one of E8P/E8P4/E8P5/S4D is active.
        if expert_f3_flags.iter().filter(|&&v| v).count() > 1 {
            return Err(RuntimeError::Config(
                "conflicting Metal expert formats (Q38_E8P/Q38_E8P4/Q38_E8P5/Q38_S4D): at most one may be active".into(),
            ));
        }
    }
    // R6 M1: `s4d_fmt()` runs for `Q38_MOE_MIX` and whenever `s4d_on()` is true (including `Q38_MOE3_REAL`).
    if moe_mix.is_some() || expert_f3_flags[3] {
        validate_s4d_as_env(&get_env)?;
    }
    Ok(OverlayPlan {
        dense4_dir,
        dense3_dir,
        moe_mix,
        expert_f3_flags,
    })
}

fn parse_moe_mix_env<F, R>(get_env: &F, read_file: &R) -> Result<Option<ParsedMoeMix>>
where
    F: Fn(&str) -> Option<String>,
    R: Fn(&str) -> std::io::Result<Vec<u8>>,
{
    let Some(path) = get_env("Q38_MOE_MIX") else {
        return Ok(None);
    };
    if path.trim().is_empty() {
        return Err(RuntimeError::Config("Q38_MOE_MIX must not be empty".into()));
    }
    let raw =
        read_file(&path).map_err(|e| RuntimeError::Config(format!("Q38_MOE_MIX={path}: {e}")))?;
    let val: serde_json::Value = serde_json::from_slice(&raw)
        .map_err(|e| RuntimeError::Config(format!("Q38_MOE_MIX={path}: invalid JSON: {e}")))?;
    let layers_obj = val
        .get("layers")
        .and_then(|v| v.as_object())
        .ok_or_else(|| RuntimeError::Config("Q38_MOE_MIX: missing \"layers\" object".into()))?;
    if layers_obj.len() > 100 {
        return Err(RuntimeError::Config(format!(
            "Q38_MOE_MIX: {} layers exceeds 2-digit layer_XX_ filename limit",
            layers_obj.len()
        )));
    }
    let mix_dirs_raw = get_env("Q38_MIX_DIRS").ok_or_else(|| {
        RuntimeError::Config("Q38_MOE_MIX requires Q38_MIX_DIRS=3=<dir>,4=<dir>,5=<dir>".into())
    })?;
    let mut dirs = BTreeMap::new();
    for kv in mix_dirs_raw.split(',') {
        let (k, v) = kv
            .split_once('=')
            .ok_or_else(|| RuntimeError::Config(format!("Q38_MIX_DIRS: malformed entry '{kv}'")))?;
        let p = k
            .parse::<usize>()
            .map_err(|_| RuntimeError::Config(format!("Q38_MIX_DIRS: invalid plane key '{k}'")))?;
        if v.trim().is_empty() {
            return Err(RuntimeError::Config(format!(
                "Q38_MIX_DIRS: empty directory for plane {p}"
            )));
        }
        dirs.insert(p, PathBuf::from(v));
    }
    let mut layers = Vec::with_capacity(layers_obj.len());
    for l in 0..layers_obj.len() {
        let e = layers_obj
            .get(&l.to_string())
            .ok_or_else(|| RuntimeError::Config(format!("Q38_MOE_MIX: missing layer key '{l}'")))?;
        let mut pair = [0usize; 2];
        for (idx, field) in ["egu", "ed"].iter().enumerate() {
            let p = e.get(*field).and_then(|v| v.as_u64()).ok_or_else(|| {
                RuntimeError::Config(format!("Q38_MOE_MIX: layer {l} missing '{field}'"))
            })? as usize;
            if !matches!(p, 3 | 4 | 5 | 14) {
                return Err(RuntimeError::Config(format!(
                    "Q38_MOE_MIX: unsupported plane count {p} (expected 3|4|5|14)"
                )));
            }
            if !dirs.contains_key(&p) {
                return Err(RuntimeError::Config(format!(
                    "Q38_MIX_DIRS: missing directory for {p}-plane"
                )));
            }
            pair[idx] = p;
        }
        layers.push((pair[0], pair[1]));
    }
    Ok(Some(ParsedMoeMix { layers, dirs }))
}

/// Validate affine `lm_head.{weight,scales,biases}` exact tensor shapes (`[vocab, packed_cols]`
/// and `[vocab, groups]`) and strict `BF16` scales/biases dtype before loading (B3/M-B3a).
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn validate_affine_lm_head_shapes(
    vocab: usize,
    d: usize,
    weight: TensorShapeDesc<'_>,
    scales: TensorShapeDesc<'_>,
    biases: TensorShapeDesc<'_>,
) -> Result<()> {
    if vocab == 0 || d == 0 || !d.is_multiple_of(64) {
        return Err(RuntimeError::Format(format!(
            "invalid affine lm_head dimensions (vocab={vocab}, d={d})"
        )));
    }
    let w_elem_bytes = match weight.dtype {
        "U32" | "I32" => 4usize,
        "U8" | "I8" => 1usize,
        other => {
            return Err(RuntimeError::Format(format!(
                "unsupported affine lm_head.weight dtype '{other}'"
            )));
        }
    };
    let packed_cols = d / w_elem_bytes;
    let expect_w_bytes = vocab
        .checked_mul(d)
        .ok_or_else(|| RuntimeError::Format("affine lm_head.weight byte overflow".into()))?;
    if weight.shape != [vocab, packed_cols] || weight.byte_len != expect_w_bytes {
        return Err(RuntimeError::Format(format!(
            "affine lm_head.weight shape {:?} ({}B) != expected [{vocab}, {packed_cols}] ({expect_w_bytes}B)",
            weight.shape, weight.byte_len
        )));
    }
    let groups = d / 64;
    let expect_sb_bytes = vocab
        .checked_mul(groups)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| RuntimeError::Format("affine lm_head scales/biases overflow".into()))?;
    for (name, desc) in [("scales", scales), ("biases", biases)] {
        // M-B3a: `k_lm` unpacks affine `sb` strictly as BF16 (`msl.rs`); reject F16/U16/etc.
        if desc.dtype != "BF16" {
            return Err(RuntimeError::Format(format!(
                "unsupported affine lm_head.{name} dtype '{}' (expected 'BF16')",
                desc.dtype
            )));
        }
        if desc.shape != [vocab, groups] || desc.byte_len != expect_sb_bytes {
            return Err(RuntimeError::Format(format!(
                "affine lm_head.{name} shape {:?} ({}B) != expected [{vocab}, {groups}] ({expect_sb_bytes}B)",
                desc.shape, desc.byte_len
            )));
        }
    }
    Ok(())
}

/// Validate checkpoint vocab, model preset vocab, loaded `lm_head` output width, and `s.lg`
/// capacity at device open (B3).
#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_vocab_and_head_capacity(
    bundle_vocab: usize,
    cfg_vocab: usize,
    cfg_d: usize,
    max_verify_w: usize,
    s_lg_bytes: usize,
    stq_lm_n: Option<usize>,
    aff8_lm_q_bytes: usize,
    aff8_lm_sb_bytes: usize,
) -> Result<()> {
    if bundle_vocab == 0 || bundle_vocab != cfg_vocab {
        return Err(RuntimeError::Format(format!(
            "checkpoint vocab_size ({bundle_vocab}) does not match Metal preset vocab ({cfg_vocab})"
        )));
    }
    checked_f32_slice_bytes(bundle_vocab, s_lg_bytes, "Model.s.lg")?;
    let _verify_bytes = max_verify_w
        .checked_mul(bundle_vocab)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| {
            RuntimeError::Config(format!(
                "Metal verify logits capacity overflow (w={max_verify_w}, vocab={bundle_vocab})"
            ))
        })?;
    if let Some(n) = stq_lm_n {
        if n != bundle_vocab {
            return Err(RuntimeError::Format(format!(
                "STQ lm_head output width ({n}) != vocab_size ({bundle_vocab})"
            )));
        }
    } else {
        let need_q = bundle_vocab
            .checked_mul(cfg_d)
            .ok_or_else(|| RuntimeError::Format("aff8 lm_head weight size overflow".into()))?;
        let need_sb = bundle_vocab
            .checked_mul(cfg_d / 64)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| RuntimeError::Format("aff8 lm_head sb size overflow".into()))?;
        if aff8_lm_q_bytes < need_q || aff8_lm_sb_bytes < need_sb {
            return Err(RuntimeError::Format(format!(
                "aff8 lm_head buffers too small for vocab={bundle_vocab} d={cfg_d} (q={aff8_lm_q_bytes}B/{need_q}B, sb={aff8_lm_sb_bytes}B/{need_sb}B)"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "open_guards_tests.rs"]
mod tests;
