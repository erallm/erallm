//! Helper routines for [`super::step::MetalStepDevice`]: locked checkpoint opening (B2/B3/M4),
//! `Mtp2` serial fallback, `Standard` two-CB decode (B1/B3), and telemetry snapshot formatting.

use std::path::Path;
use std::sync::Mutex;

use erallm_runtime::{BackendLoadSpec, ModelConfig, Result, RuntimeError, StepMode, StepOutput};

use super::guards::{panic_payload_to_string, MetalSpecMode, QuarantineReaper};
use super::open_guards::{
    resolve_overlay_plan_from_lookup, should_load_mtp, validate_stage_capacity,
    validate_vocab_and_head_capacity, KernelModelProfile, ProcessGlobalMetalProfile,
    ProcessMetalLockState, RopeProfile,
};
use super::open_ple_guards::{
    dir_contains_suffix, probe_loaded_ngram_bounds, validate_loaded_ple_runtime,
    validate_ple_config_and_coverage, ParsedMoeMix, VerifiedPleMetadata,
};
use super::ple_preflight::{
    validate_effective_ple_membership, validate_loaded_ple_mask, validate_metal_single_ple,
    PleProjDims,
};
use super::prefill_auto::{preflight_metal_open, resolve_prefill_open, PrefillEnvSnapshot};
pub(crate) use super::prefix_io::collect_memory_stats;
use super::spec_exec::{
    eval_head_from_h0, prefill_prefix_pure, w6_open_gate, zero_toks_from, CbSink, MetalSpecBuffers,
};
use super::spec_runtime::{
    check_wave6b_lm_head, query_gdn_prefill_pipeline, resolve_metal_dyn_c_csv,
    resolve_wave6b_lm_head_metadata, MetalSpecEnvConfig, SpecWidthPolicy, Tri, Wave6bEnvCfg,
};
pub(crate) use super::spec_verify::{run_mtp2_serial, run_standard_decode};
#[cfg(test)]
pub(crate) use super::store_preflight::open_mix_overlay_store;
use super::store_preflight::{
    parse_emb_q8_env, store_tensor_desc, validate_store_tensors, StorePreflight,
};
use super::{preflight_metal_max_seq, resolve_metal_max_context};

/// Process-wide lock serializing global `prefill_m` / profile / scratch setup (B2).
static METAL_OPEN_LOCK: Mutex<()> = Mutex::new(());
/// Locked process-global Metal profile + active device lease state (B2/M-B2/R10-M2).
static LOCKED_PROCESS_PROFILE: Mutex<ProcessMetalLockState> =
    Mutex::new(ProcessMetalLockState::new());

#[cfg(test)]
pub(crate) fn locked_process_profile_snapshot() -> ProcessMetalLockState {
    LOCKED_PROCESS_PROFILE
        .lock()
        .expect("Metal process profile lock not poisoned")
        .clone()
}
/// Deferred-drop reaper keeping timed-out CBs and GPU/mmap owners alive until completion (B1).
static QUARANTINE_REAPER: QuarantineReaper = QuarantineReaper::new();

/// RAII lease keeping `active_devices` non-zero while a `MetalStepDevice` is live or parked (R10-M2).
pub(crate) struct ActiveMetalDeviceLease;

impl Drop for ActiveMetalDeviceLease {
    fn drop(&mut self) {
        crate::eng::set_bmax_override(None);
        LOCKED_PROCESS_PROFILE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .release_device_lease();
    }
}

/// Owned Metal GPU and mmap backing resources moved intact to [`QUARANTINE_REAPER`] on
/// quarantined drop so no-copy PLE/weight mmaps cannot unmap under an in-flight GPU CB (B1).
pub(crate) struct MetalGpuResources {
    pub model: crate::run::Model,
    pub mtp: Option<crate::mtp::Mtp>,
    pub spec_bufs: MetalSpecBuffers,
    pub _device_lease: ActiveMetalDeviceLease,
}

// SAFETY: Exclusively owned by `MetalStepDevice` (`&mut self`) or parked inside `QUARANTINE_REAPER`
// until every retained timed-out CB reaches terminal `Completed` / `Error`.
unsafe impl Send for MetalGpuResources {}

impl Drop for MetalGpuResources {
    fn drop(&mut self) {
        crate::probit::report_stats_buf(
            &self.model.s.probit_stats,
            self.model.s.probit_stats_print,
            "final",
        );
    }
}

pub(crate) fn reap_quarantined_devices() {
    let _ = QUARANTINE_REAPER.reap();
}

/// Serialize offline MSL export against `METAL_OPEN_LOCK` and isolate it from live
/// `MetalStepDevice::open` in the same process BEFORE `library_src()` mutates any `q38c`
/// one-way globals (`global_cfg`, `NE`, `ROPE`, `tmax`, `moe_mix`, `pe_man`, `f3_fmt`) (R7-B1/R8-B1).
pub(crate) fn run_locked_msl_audit_export<T>(f: impl FnOnce() -> Result<T>) -> Result<T> {
    let _open_guard = METAL_OPEN_LOCK
        .lock()
        .map_err(|_| RuntimeError::Runtime("Metal open lock poisoned".into()))?;
    let _plan = resolve_overlay_plan_from_lookup(
        |k| std::env::var(k).ok(),
        |p| std::fs::read(p),
        dir_contains_suffix,
    )?;
    {
        let mut locked = LOCKED_PROCESS_PROFILE
            .lock()
            .map_err(|_| RuntimeError::Runtime("Metal process profile lock poisoned".into()))?;
        locked.ensure_no_active_device()?;
        locked.profile.begin_audit_export()?;
    }
    f()
}

pub(crate) fn park_quarantined_resources(cbs: Vec<metal::CommandBuffer>, res: MetalGpuResources) {
    struct SendCbs(Vec<metal::CommandBuffer>);
    // SAFETY: `MTLCommandBuffer::status()` is thread-safe and ObjC release is safe across threads.
    unsafe impl Send for SendCbs {}

    let send_cbs = SendCbs(cbs);
    QUARANTINE_REAPER.defer_until_terminal(
        move || {
            send_cbs.0.iter().all(|cb| {
                matches!(
                    cb.status(),
                    metal::MTLCommandBufferStatus::Completed | metal::MTLCommandBufferStatus::Error
                )
            })
        },
        res,
    );
}

pub(crate) struct LoadedMetalBundle {
    pub config: ModelConfig,
    pub default_stop_ids: Vec<u32>,
    pub allocated_prefill_m: usize,
    pub effective_max_context: usize,
    pub has_gdn_prefill_pipeline: bool,
    pub spec_mode: MetalSpecMode,
    pub env_cfg: MetalSpecEnvConfig,
    pub v2_fused_floor: bool,
    pub dyn_c_csv: String,
    pub model: crate::run::Model,
    pub mtp: Option<crate::mtp::Mtp>,
    pub device_lease: ActiveMetalDeviceLease,
}

fn store_read_i64_tensor(
    store: &crate::st::Store,
    key: &str,
    expected_len: usize,
) -> Result<Vec<i64>> {
    let info = store
        .t
        .get(key)
        .ok_or_else(|| RuntimeError::Format(format!("missing PLE metadata tensor '{key}'")))?;
    if info.dtype != "I64" {
        return Err(RuntimeError::Format(format!(
            "PLE metadata tensor '{key}' dtype '{}' != 'I64'",
            info.dtype
        )));
    }
    let need = expected_len
        .checked_mul(8)
        .ok_or_else(|| RuntimeError::Format(format!("PLE metadata '{key}' len overflow")))?;
    let bytes = store
        .maps
        .get(info.file)
        .and_then(|m| m.get(info.start..info.end))
        .ok_or_else(|| RuntimeError::Format(format!("PLE metadata '{key}' range OOB")))?;
    if bytes.len() != need {
        return Err(RuntimeError::Format(format!(
            "PLE metadata '{key}' byte len {} != {need}",
            bytes.len()
        )));
    }
    Ok(bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| i64::from_le_bytes(*c))
        .collect())
}

fn validate_checkpoint_model_cfg(
    checkpoint_dir: &Path,
    raw_json: &serde_json::Value,
    config: &ModelConfig,
) -> Result<crate::model_cfg::ModelCfg> {
    let mcfg = crate::model_cfg::ModelCfg::from_topology_json(raw_json).map_err(|e| {
        RuntimeError::Format(format!(
            "invalid Metal ModelCfg in {}: {e}",
            checkpoint_dir.display()
        ))
    })?;
    crate::attn::validate_attn_rope_geometry(mcfg.qsa_hd, mcfg.qsa_rot, &mcfg.rope)
        .map_err(|e| RuntimeError::Format(format!("{}: {e}", checkpoint_dir.display())))?;
    if config.vocab != mcfg.vocab || config.hidden_size != mcfg.d {
        return Err(RuntimeError::Format(format!(
            "checkpoint geometry (vocab={}, d={}) != Metal ModelCfg (vocab={}, d={})",
            config.vocab, config.hidden_size, mcfg.vocab, mcfg.d
        )));
    }
    if config.ple_layer_ids != mcfg.ple_layer_ids {
        return Err(RuntimeError::Format(format!(
            "checkpoint ple_layer_ids {:?} != Metal ModelCfg ple_layer_ids {:?}",
            config.ple_layer_ids, mcfg.ple_layer_ids
        )));
    }
    Ok(mcfg)
}

fn inspect_process_profile(
    spec: &BackendLoadSpec,
    checkpoint: &erallm_runtime::CheckpointConfig,
    store: &crate::st::Store,
    mcfg: crate::model_cfg::ModelCfg,
    preflight: &StorePreflight,
    probit: Option<&crate::probit::ProbitRequest>,
) -> Result<(
    ProcessGlobalMetalProfile,
    crate::model_cfg::ModelCfg,
    VerifiedPleMetadata,
)> {
    let stq_on = crate::eng::is_stq_store(store);
    // Opt-in probit routing: STQ MoE only. Every layer (trunk + MTP) needs STQ experts and a BF16 router so the affine /
    // Q38_MEGA / Track-10 / MMA8 hard top-K writers (hcmoe, mega, t10, mma8) can never run with the 9-slot router.
    let mcfg = match probit {
        None => mcfg,
        Some(req) => {
            crate::probit::check_store(
                |k| store.t.contains_key(k),
                |k| store.t.get(k).map(|i| i.dtype.clone()),
                mcfg.nl,
                stq_on,
                crate::run::mega_on(),
                std::env::var("Q38_RTR_BF16").as_deref() == Ok("0"),
            )
            .map_err(RuntimeError::InvalidInput)?;
            mcfg.with_probit(req).map_err(RuntimeError::InvalidInput)?
        }
    };
    let (q4ples1_present, ple_bf16_present, ple_weight_scale_bits, table_rows, ple_label) =
        match checkpoint.ple_path() {
            Some(sp_path) => {
                let h = crate::ple::Q4Ples1Header::read_header(sp_path).map_err(|e| {
                    RuntimeError::Format(format!("PLE Q4PLES1 header {}: {e}", sp_path.display()))
                })?;
                crate::ple::validate_ple_head_dim(
                    h.head_dim,
                    mcfg.ple_head_dim,
                    "Q4PLES1",
                    sp_path,
                )
                .map_err(RuntimeError::Format)?;
                crate::ple::plan_code_shards(h.total_rows, h.code_bytes).map_err(|e| {
                    RuntimeError::Format(format!("PLE Q4PLES1 shards {}: {e}", sp_path.display()))
                })?;
                // One PLE scale authority: every enabled PLE layer's Safetensors scalar (whatever
                // the `ple_layer_ids` order) must equal the Q4PLES1 header.
                erallm_runtime::checkpoint::reconcile_ple_weight_scales(
                    checkpoint.layer_has_ple(),
                    h.weight_scale,
                    |k| store.t.get(k).map(|i| (i.dtype.as_str(), store.bytes(k))),
                )?;
                checkpoint.ple_eos_token_id()?;
                (
                    true,
                    false,
                    h.weight_scale.to_bits(),
                    h.total_rows,
                    "Q4PLES1",
                )
            }
            None => {
                return Err(RuntimeError::Format(format!(
                    "missing PLE table: {}/manifest.json declares no aux_containers.ple Q4PLES1 container",
                    spec.checkpoint_dir.display()
                )));
            }
        };
    let verified_ple = validate_ple_config_and_coverage(
        checkpoint.document(),
        mcfg.vocab,
        mcfg.ple_head_dim,
        table_rows,
        ple_label,
        |k, n| store_read_i64_tensor(store, k, n),
    )?;
    let ple_dims = PleProjDims::from_model_cfg(&mcfg)?;
    validate_effective_ple_membership(
        store,
        &preflight.overlays,
        preflight.frt_overlay_idx,
        checkpoint.layer_has_ple(),
        ple_dims,
        &spec.checkpoint_dir,
    )?;
    Ok((
        ProcessGlobalMetalProfile {
            model: KernelModelProfile::from_model_cfg(&mcfg),
            emb_bits: preflight.effective_emb_bits,
            stq_on,
            q4ples1_present,
            ple_bf16_present,
            ple_weight_scale_bits,
            moe_mix: preflight.overlay_plan.moe_mix.clone(),
            expert_f3_flags: preflight.overlay_plan.expert_f3_flags,
        },
        mcfg,
        verified_ple,
    ))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_prefill_miss_or_partial_gpu(
    model: &crate::run::Model,
    active_mtp: Option<&crate::mtp::Mtp>,
    prompt_ids: &[u32],
    start: usize,
    need_reset: bool,
    mode: StepMode,
    vocab: usize,
    allocated_prefill_m: usize,
    has_gdn_prefill_pipeline: bool,
    sink: &mut CbSink<'_>,
) -> Result<(StepOutput, Option<u32>)> {
    let p = prompt_ids.len();
    if need_reset {
        crate::eng::reset(&model.s, &model.layers);
        if let Some(mt) = active_mtp {
            crate::eng::reset(&model.s, std::slice::from_ref(&mt.layer));
        }
    }
    crate::run::put(&model.s.toks, 0, prompt_ids);
    zero_toks_from(&model.s, p);
    prefill_prefix_pure(
        model,
        active_mtp,
        prompt_ids,
        start,
        allocated_prefill_m,
        has_gdn_prefill_pipeline,
        sink,
    )?;
    let (tok_opt, lg_opt) = eval_head_from_h0(model, p, mode, vocab, sink)?;
    let out = match (tok_opt, lg_opt) {
        (Some(t), _) => StepOutput::Tokens(vec![t]),
        (_, Some(lg)) => StepOutput::Logits(lg),
        _ => unreachable!(),
    };
    Ok((out, tok_opt))
}

fn restore_mutable_q38c_globals(p: &ProcessGlobalMetalProfile) {
    crate::st::set_emb_bits(p.emb_bits);
    crate::eng::set_rope_cfg(p.model.rope.to_rope_config());
    crate::eng::set_stq_on(p.stq_on);
    crate::eng::set_q4ples1(p.q4ples1_present);
    crate::eng::set_ple_bf16(p.ple_bf16_present);
    crate::eng::set_ple_weight_scale(f32::from_bits(p.ple_weight_scale_bits));
}

fn collect_actual_loaded_profile(
    incoming: &ProcessGlobalMetalProfile,
) -> ProcessGlobalMetalProfile {
    let mut km = KernelModelProfile::from_model_cfg(crate::model_cfg::global_cfg());
    km.rope = RopeProfile::from_rope_config(&crate::eng::rope_cfg());
    let moe_mix = crate::moe_frt::moe_mix().map(|m| ParsedMoeMix {
        layers: m.layers.clone(),
        dirs: m.dirs.clone(),
    });
    let expert_f3_flags = if crate::eng::moe3_kernels() {
        [
            crate::moe_frt::e8p_on(),
            crate::moe_frt::e8p4_on(),
            crate::moe_frt::e8p5_on(),
            crate::moe_frt::s4d_on(),
        ]
    } else {
        incoming.expert_f3_flags
    };
    // R12-m1: Always capture ALL live `q38c` process globals including `eng::ple_weight_scale()`.
    ProcessGlobalMetalProfile {
        model: km,
        emb_bits: crate::st::emb_bits(),
        stq_on: crate::eng::stq_on(),
        q4ples1_present: crate::eng::q4ples1(),
        ple_bf16_present: crate::eng::ple_bf16(),
        ple_weight_scale_bits: crate::eng::ple_weight_scale().to_bits(),
        moe_mix,
        expert_f3_flags,
    }
}

fn verify_loaded_model_and_ple(
    locked: &mut ProcessMetalLockState,
    model: &mut crate::run::Model,
    pf_tri: &mut super::prefill_auto::PrefillTri,
    checkpoint: &erallm_runtime::CheckpointConfig,
    incoming_profile: &ProcessGlobalMetalProfile,
    expected_ple: &VerifiedPleMetadata,
    bundle_vocab: usize,
) -> Result<(ProcessGlobalMetalProfile, bool)> {
    let actual_profile = collect_actual_loaded_profile(incoming_profile);
    let check = (|| -> Result<(ProcessGlobalMetalProfile, bool)> {
        let verified = locked
            .profile
            .reconcile_loaded_profile(incoming_profile, actual_profile)?;
        if !verified.q4ples1_present
            || verified.ple_bf16_present
            || model.ng.weight_scale().to_bits() != verified.ple_weight_scale_bits
        {
            return Err(RuntimeError::Config(
                "loaded model.ng PLE format/weight_scale diverges from q38c process globals".into(),
            ));
        }
        if model.layers.len() != incoming_profile.model.nl {
            return Err(RuntimeError::Config(format!(
                "loaded layer count {} != preflight {}",
                model.layers.len(),
                incoming_profile.model.nl
            )));
        }
        let actual_ple_mask: Vec<bool> = model.layers.iter().map(|ly| ly.ple.is_some()).collect();
        validate_loaded_ple_mask(checkpoint.layer_has_ple(), &actual_ple_mask)?;
        let actual_linear: Vec<bool> = model
            .layers
            .iter()
            .map(|ly| matches!(ly.mix, crate::eng::Mix::Gdn { .. }))
            .collect();
        if actual_linear != checkpoint.layer_is_linear() {
            return Err(RuntimeError::Config(
                "loaded layer_is_linear mask mismatches checkpoint layer schedule".into(),
            ));
        }
        let max_rows = validate_loaded_ple_runtime(
            expected_ple,
            &model.ng.mult,
            &model.ng.sizes,
            &model.ng.offs,
            model.ng.eos,
            model.ng.ple_hdim,
            model.ng.vocab_size,
            Some(model.ng.trellis.header.total_rows),
        )?;
        // R12-M1/R13-B1/R13-M1: Probe live TRELLIS/BF16 backing (rejects legacy/NGL before gather).
        probe_loaded_ngram_bounds(
            &model.ng,
            &expected_ple.offs,
            &max_rows,
            expected_ple.table_rows,
        )?;
        validate_stage_capacity(
            model.s.stage.length() as usize,
            crate::eng::nslot(),
            model.ng.slot_bytes(),
        )?;
        let mcfg = crate::model_cfg::global_cfg();
        validate_vocab_and_head_capacity(
            bundle_vocab,
            mcfg.vocab,
            mcfg.d,
            crate::eng::MMAX,
            model.s.lg.length() as usize,
            model.hd.stq_lm.as_ref().map(|(_, sm)| sm.n),
            model.hd.lm_q.length() as usize,
            model.hd.lm_sb.length() as usize,
        )?;
        // M1: Query actual compiled GDN prefill pipeline in `Kern` once at open (0 GPU work) and reuse.
        let has_gdn_pf = query_gdn_prefill_pipeline(model);
        w6_open_gate(model, has_gdn_pf, pf_tri)?;
        Ok((verified, has_gdn_pf))
    })();
    if check.is_err() {
        if let Some(prev) = locked.profile.ready_profile().cloned() {
            restore_mutable_q38c_globals(&prev);
        }
    }
    check
}

struct LockedMetalLoad {
    model: crate::run::Model,
    mtp: Option<crate::mtp::Mtp>,
    spec_mode: MetalSpecMode,
    allocated_prefill_m: usize,
    effective_max_context: usize,
    has_gdn_prefill_pipeline: bool,
    device_lease: ActiveMetalDeviceLease,
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn load_model_under_lock(
    spec: &BackendLoadSpec,
    checkpoint: &erallm_runtime::CheckpointConfig,
    store: &crate::st::Store,
    config: &ModelConfig,
    spec_cfg: &erallm_runtime::ResolvedSpeculativeConfig,
    incoming_profile: ProcessGlobalMetalProfile,
    incoming_mcfg: crate::model_cfg::ModelCfg,
    expected_ple: &VerifiedPleMetadata,
    w4: crate::wave4::Wave4Cfg,
    pf_snap: &PrefillEnvSnapshot,
    w6b: Wave6bEnvCfg,
    lm_argmax_mode: Tri,
) -> Result<LockedMetalLoad> {
    let mut w6b = w6b;
    let width_policy = spec_cfg.env_cfg.width_policy;
    let poison = |m| RuntimeError::Runtime(format!("Metal {m} lock poisoned"));
    let _open_guard = METAL_OPEN_LOCK.lock().map_err(|_| poison("open"))?;
    let mut locked = LOCKED_PROCESS_PROFILE
        .lock()
        .map_err(|_| poison("process profile"))?;
    locked.ensure_no_active_device()?;
    locked.profile.verify_compat(&incoming_profile)?;
    let effective_max_context = resolve_metal_max_context(spec)?;
    let topk = crate::qsa::cached_or_parse_topk(pf_snap.raw_get(crate::qsa::ENV_QSA_TOPK))
        .map_err(RuntimeError::Config)?;
    let mps_dev_ok = metal::Device::system_default()
        .is_some_and(|d| crate::mps_pf::ffi::mps_supports_device(&d));
    let pf = resolve_prefill_open(
        pf_snap,
        (spec.prefill_m, spec.prefill_m_explicit),
        (crate::eng::tmax(), crate::eng::nslot(), topk),
        mps_dev_ok,
        &incoming_mcfg,
    )?;
    let (w2, w6, chunk_m, mut pf_tri) = (pf.w2, pf.w6, pf.chunk_m, pf.tri);
    w6b.sync_prefill(pf_tri);
    if w6b.decode == Tri::Auto
        && crate::stq_kern::wave6h_cfg::validate_shape_cfg(&incoming_mcfg).is_err()
    {
        w6b.decode = Tri::Off;
    }
    let (w3, resolved_decode) =
        crate::qsa::wave3::open_w6h_tri(pf_snap.raw_lookup(), topk, &incoming_mcfg, w6b.decode)
            .map_err(RuntimeError::Config)?;
    w6b.decode = resolved_decode;
    let actual_mix = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        crate::moe_frt::moe_mix().map(|m| ParsedMoeMix {
            layers: m.layers.clone(),
            dirs: m.dirs.clone(),
        })
    }))
    .map_err(|p| {
        RuntimeError::Runtime(format!(
            "Metal Q38_MOE_MIX init failed: {}",
            panic_payload_to_string(p)
        ))
    })?;
    locked.profile.mark_entering_load(&incoming_profile);
    if actual_mix != incoming_profile.moe_mix {
        locked.profile.sync_actual_moe_mix(actual_mix);
        return Err(RuntimeError::Config(
            "Q38_MOE_MIX manifest changed between preflight validation and q38c initialization"
                .into(),
        ));
    }
    crate::model_cfg::init_global_cfg(incoming_mcfg);
    crate::qsa::init_topk(topk);
    restore_mutable_q38c_globals(&incoming_profile);
    let pf_pin = crate::prefill::PrefillMGuard::pin(chunk_m);
    let bmax_pin = crate::eng::BmaxPinGuard::pin(w6.bmax_raw);
    let alloc_m = crate::prefill::prefill_m();
    let (mut model, mtp) = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut model = crate::run::load_model_with_prefill_tri(
            store,
            w2,
            w3,
            w4,
            w6,
            lm_argmax_mode,
            w6b.decode,
            &mut pf_tri,
        )?;
        model.try_bind_prefill_waves_tri(&mut pf_tri)?;
        let mtp = should_load_mtp(
            spec_cfg.load_mtp,
            width_policy,
            model.k.fuse,
            model.k.mega.is_some(),
        )
        .then(|| {
            crate::mtp::Mtp::with_rows_and_mscr(
                &model.dev,
                &crate::eng::Loader::new(store),
                model.s.prefill_rows,
                model.s.w6cfg.bmax_raw,
            )
        });
        Ok::<_, RuntimeError>((model, mtp))
    }))
    .unwrap_or_else(|p| {
        Err(RuntimeError::Runtime(format!(
            "Metal checkpoint load failed: {}",
            panic_payload_to_string(p)
        )))
    }) {
        Ok(pair) => pair,
        Err(err) => {
            if let Some(prev) = locked.profile.ready_profile().cloned() {
                restore_mutable_q38c_globals(&prev);
            } else {
                locked
                    .profile
                    .reconcile_on_load_panic(collect_actual_loaded_profile(&incoming_profile));
            }
            return Err(err);
        }
    };
    let (verified_profile, has_gdn_pf) = verify_loaded_model_and_ple(
        &mut locked,
        &mut model,
        &mut pf_tri,
        checkpoint,
        &incoming_profile,
        expected_ple,
        config.vocab,
    )?;
    w6b.sync_prefill(pf_tri);
    let open_spec = crate::stq_kern::wave6h_cfg::bind(w6b.w6h(), &mut model, mtp.as_ref())
        .and_then(|()| crate::mps_pf::bind(w6b.mps_pf, &mut model, mtp.as_ref(), has_gdn_pf))
        .and_then(|()| check_wave6b_lm_head(w6b.lm_argmax == Tri::On, model.lmh.as_ref()))
        .and_then(|()| super::guards::resolve_open_spec(&model, mtp, width_policy));
    let (spec_mode, mtp) = match open_spec {
        Ok(v) => v,
        Err(err) => {
            if let Some(prev) = locked.profile.ready_profile().cloned() {
                restore_mutable_q38c_globals(&prev);
            }
            return Err(err);
        }
    };
    locked.profile.promote_ready(verified_profile);
    locked.acquire_device_lease();
    bmax_pin.disarm();
    pf_pin.disarm();
    Ok(LockedMetalLoad {
        model,
        mtp,
        spec_mode,
        allocated_prefill_m: alloc_m,
        effective_max_context,
        has_gdn_prefill_pipeline: has_gdn_pf,
        device_lease: ActiveMetalDeviceLease,
    })
}

/// R1-M1: parse + validate `Q38_QSA_TOPK` and the Wave 3 toggles without panicking. Runs before `METAL_OPEN_LOCK` /
/// `LOCKED_PROCESS_PROFILE` (open and audit export), so a malformed value can never unwind under (and poison) a lock,
/// whether or not Wave 3 is on.
pub(crate) fn preflight_qsa_env(
    get: impl Fn(&str) -> std::result::Result<String, std::env::VarError>,
) -> Result<crate::qsa::wave3::Wave3QsaCfg> {
    let topk =
        crate::qsa::parse_topk(get(crate::qsa::ENV_QSA_TOPK)).map_err(RuntimeError::Config)?;
    crate::qsa::wave3::open_cfg(get, topk, None).map_err(RuntimeError::Config)
}

/// ADR-0003 Wave 4: parse + validate `ERALLM_METAL_K6_M6` / `ERALLM_METAL_MTP_MAX_DRAFTS` without panicking, before
/// `METAL_OPEN_LOCK` / `LOCKED_PROCESS_PROFILE` and before any q38c global is touched (no process-wide cache).
pub(crate) fn preflight_wave4_env(
    get: impl Fn(&str) -> std::result::Result<String, std::env::VarError>,
) -> Result<crate::wave4::Wave4Cfg> {
    crate::wave4::open_cfg(get).map_err(RuntimeError::Config)
}

pub(crate) fn load_metal_bundle_locked(spec: &BackendLoadSpec) -> Result<LoadedMetalBundle> {
    spec.reject_unknown_extra("metal", &crate::probit::EXTRA_KEYS)?;
    // Per-open opt-in (never cached process-wide): `BackendLoadSpec::extra`, else `ERALLM_PROBIT_*`.
    let probit_req = crate::probit::ProbitRequest::parse(&spec.extra, |k| std::env::var(k).ok())
        .map_err(RuntimeError::InvalidInput)?;
    let probit_stats_print =
        crate::probit::parse_stats_env(std::env::var(crate::probit::ENV_STATS).ok().as_deref())
            .map_err(RuntimeError::InvalidInput)?;
    preflight_metal_max_seq(spec, crate::eng::cached_tmax(), std::env::var("Q38_TMAX"))?;
    if !(1..=crate::prefill::PREFILL_M_MAX).contains(&spec.prefill_m) {
        return Err(RuntimeError::Config(format!(
            "prefill_m={} out of range 1..={}",
            spec.prefill_m,
            crate::prefill::PREFILL_M_MAX
        )));
    }
    // m-M4: Validate explicit Metal spec width, Wave 6B/prefill toggles, and `Q38_EMB_Q8` before files/locks.
    let (env_cfg, mut w6b, mut pf_snap) = preflight_metal_open(spec.prefill_m)?;
    let emb_q8_override = parse_emb_q8_env(std::env::var("Q38_EMB_Q8"))?;
    // R1-M1: a malformed `Q38_QSA_TOPK` / Wave 3 / Wave 4 toggle is a config error here, before `METAL_OPEN_LOCK`.
    preflight_qsa_env(pf_snap.raw_lookup())?;
    let w4 = preflight_wave4_env(|k| std::env::var(k))?;

    // One validated open per load; the configuration is passed explicitly from here on.
    let checkpoint = std::sync::Arc::new(erallm_runtime::CheckpointConfig::open(
        &spec.checkpoint_dir,
    )?);
    validate_metal_single_ple(checkpoint.layer_has_ple())?;
    if !checkpoint.norm_topk_prob() {
        return Err(RuntimeError::Format(
            "Metal backend requires architecture.topology.norm_topk_prob=true (unnormalized top-k routing is not implemented)"
                .into(),
        ));
    }
    if checkpoint.shard_files().is_empty() {
        return Err(RuntimeError::Format(format!(
            "no safetensors shards declared by {}/manifest.json",
            spec.checkpoint_dir.display()
        )));
    }
    let config = checkpoint.config().clone();
    let default_stop_ids = checkpoint.eos_token_ids().to_vec();
    let spec_cfg =
        super::speculative_resolve::resolve_metal_speculative(spec, &checkpoint, env_cfg)?;

    // M-B2: Validate `ModelCfg`, rotary geometry, and dimensions BEFORE reaping/opening shards or touching globals.
    let mcfg = validate_checkpoint_model_cfg(&spec.checkpoint_dir, checkpoint.document(), &config)?;
    reap_quarantined_devices();
    let store = crate::st::Store::try_open_checkpoint(std::sync::Arc::clone(&checkpoint))
        .map_err(RuntimeError::Format)?;
    // B3/M-B3a/M-B3b/R6-B1/R2-P0.1: Validate effective overlay-resolved embedding triplet & head shapes BEFORE loading.
    let preflight = validate_store_tensors(&store, &spec.checkpoint_dir, &config, emb_q8_override)?;
    let lm_argmax_mode = resolve_wave6b_lm_head_metadata(
        w6b.lm_argmax,
        &store,
        config.hidden_size,
        config.vocab,
        store_tensor_desc,
    )?;
    w6b.decode = crate::stq_kern::wave6h_cfg::store_gate(w6b.decode, &store)?;
    let check_mtp = spec_cfg.load_mtp && spec_cfg.env_cfg.width_policy != SpecWidthPolicy::Fixed(1);
    super::spec_exec::w6_preflight_store(
        &store,
        &mcfg,
        checkpoint.layer_is_linear(),
        check_mtp,
        &mut pf_snap,
    )?;
    w6b.sync_prefill(pf_snap.tri);
    let probit = probit_req.as_ref();
    let (incoming_profile, incoming_mcfg, verified_ple) =
        inspect_process_profile(spec, &checkpoint, &store, mcfg, &preflight, probit)?;
    let has_raw_dense = preflight.has_raw_dense;
    drop(preflight);
    let (zc, rb) = (incoming_mcfg.norm_zero_centred, has_raw_dense);
    w6b.decode = crate::stq_kern::wave6h_cfg::resolve_recipe_b(w6b.decode, zc, rb);
    pf_snap.tri.apply_recipe_b(zc, rb);
    w6b.sync_prefill(pf_snap.tri);
    let opt_ins = super::recipe_b_guards::KernelOptIns::from_open(pf_snap.pinned_lookup(), &w6b)?;
    super::recipe_b_guards::validate_recipe_b_kernels(zc, rb, &opt_ins)?;

    // B2/M-mM3/R10-M1/R10-M2/R11-M1: Serialize profile checks, active lease, prefill_m, and load.
    let mut loaded = load_model_under_lock(
        spec,
        &checkpoint,
        &store,
        &config,
        &spec_cfg,
        incoming_profile,
        incoming_mcfg,
        &verified_ple,
        w4,
        &pf_snap,
        w6b,
        lm_argmax_mode,
    )?;
    loaded.model.s.probit_stats_print =
        probit_stats_print && crate::model_cfg::global_cfg().probit.is_some();

    let spec_cfg =
        super::speculative_resolve::finalize_metal_speculative(spec_cfg, loaded.mtp.is_some())?;
    eprintln!("{}", spec_cfg.log_line("metal"));
    let mcfg = crate::model_cfg::global_cfg();
    let dyn_c_csv = resolve_metal_dyn_c_csv(
        mcfg.is_35b(),
        loaded.model.s.w6h.is_some(),
        mcfg.default_dyn_c(),
        std::env::var("Q38_DYN_C"),
    )?;
    Ok(LoadedMetalBundle {
        config,
        default_stop_ids,
        allocated_prefill_m: loaded.allocated_prefill_m,
        effective_max_context: loaded.effective_max_context,
        has_gdn_prefill_pipeline: loaded.has_gdn_prefill_pipeline,
        spec_mode: loaded.spec_mode,
        env_cfg: spec_cfg.env_cfg,
        v2_fused_floor: w6b.v2_fused_floor,
        dyn_c_csv,
        model: loaded.model,
        mtp: loaded.mtp,
        device_lease: loaded.device_lease,
    })
}

#[cfg(test)]
#[path = "step_support_tests.rs"]
mod tests;
