//! Shared macOS Metal command-buffer primitives, prefix-pure prefill, and MTP seed/refresh
//! helpers for unified `MxDc` speculative execution.

use erallm_runtime::{Result, RuntimeError, StepMode};
use metal::{
    Buffer, CommandBuffer, CommandBufferRef, ComputeCommandEncoderRef, MTLResourceOptions,
};

use super::cb_wait::{cb_timeout_secs, commit_tracked, TrackedCb};
use super::guards::{
    batched_prefill_unmet, checked_elem_index, checked_f32_slice_bytes, CbStatus,
    DeviceHealthState, PendingCbGuard,
};
use super::rank2::{model_trunk_plan, run_trunk_plan};
pub(crate) use super::spec_runtime::MtpSeedState;

/// Device health + timed-out CB retention sink passed to every Metal CB wait (B1).
pub(crate) struct CbSink<'a> {
    pub health: &'a mut DeviceHealthState,
    pub timed_out_cbs: &'a mut Vec<CommandBuffer>,
}

/// Active unified `MxDc` session state (`w in 1..=6` on `k_gdn_step_mx6dc_fp32_r*`).
pub(crate) struct MxDcState {
    pub c: usize,
    pub pos: usize,
    pub hist: Vec<u32>,
    pub mtp_seed: MtpSeedState,
    /// Per-prompt windowed adaptive MTP draft depth (`ERALLM_METAL_MTP_ADAPT=1`; pass-through when off).
    pub adapt: crate::wave4::AdaptiveDraftDepth,
    /// Number of MTP drafts produced on the preceding seed/verify step (excludes PLD tail tokens).
    pub last_mtp_drafts: usize,
    /// Exact provenance set by `note_verify_draft_source_hw`: true iff the upcoming greedy verify
    /// step has `mtp_drafted == 0 && pld_drafted > 0` under `ERALLM_METAL_PLD_SOTA=1`.
    pub next_verify_pure_pld: bool,
    /// True when `ERALLM_METAL_PLD_SOTA=1` is active (enables `n = 1` draft cap on pure-PLD copy steps).
    pub pld_sota: bool,
}

impl MxDcState {
    pub(crate) fn after_prefill(prompt: &[u32], has_mtp: bool, w4: crate::wave4::Wave4Cfg) -> Self {
        let p = prompt.len();
        Self {
            c: p,
            pos: p,
            hist: prompt.to_vec(),
            mtp_seed: if has_mtp {
                MtpSeedState::NeedsLayerAndDraft
            } else {
                MtpSeedState::Ready
            },
            adapt: crate::wave4::AdaptiveDraftDepth::new(w4.mtp_adapt, w4.mtp_max_drafts),
            last_mtp_drafts: 0,
            next_verify_pure_pld: false,
            pld_sota: false,
        }
    }

    pub(crate) fn observe_verify_round(&mut self, w: usize, accepted: usize, next_drafts: usize) {
        let mtp_verified = self.last_mtp_drafts.min(w.saturating_sub(1));
        let mtp_accepted = accepted.saturating_sub(1).min(mtp_verified);
        self.adapt
            .observe(mtp_verified, mtp_accepted, next_drafts > 0);
        self.last_mtp_drafts = next_drafts;
    }

    pub(crate) fn clear_cached_drafts(&mut self) {
        self.last_mtp_drafts = 0;
        self.next_verify_pure_pld = false;
        self.adapt.clear_skip_next_obs();
    }
}

/// Reusable `StorageModeShared` Metal scratch buffers for unified `MxDc` verify & MTP drafting.
pub(crate) struct MetalSpecBuffers {
    /// `u32` slots (16 = 64 B; 20 = 80 B only at `ERALLM_METAL_MTP_MAX_DRAFTS=5`): `[0..6)` greedy outputs,
    /// `[6..12)` emitted tokens (host refresh) or fused drafts `d1..d5` at `[6..6 + n)`, `[11]` seed anchor,
    /// `[12..12 + n)` host-path drafts `d1..dn` (`crate::wave4::SP_*`).
    pub sp: Buffer,
    /// 4 `u32` slots: `[0]` accepted count `A` written by `k_acceptx`.
    pub lg: Buffer,
    /// `f32` slots (4 = 16 B; 8 = 32 B only at max drafts 5): `[k - 1]` = MTP max-softmax confidence of `d_k`.
    pub phat: Buffer,
    /// Lazily allocated `6 * vocab * 4 B` (~5.96 MB) FP32 logits buffer for multi-row sampled verify.
    logits_buf: Option<Buffer>,
    logits_vocab: usize,
}

impl MetalSpecBuffers {
    pub(crate) fn new(dev: &metal::Device, max_drafts: usize) -> Self {
        let sh = MTLResourceOptions::StorageModeShared;
        Self {
            sp: dev.new_buffer(crate::wave4::sp_bytes(max_drafts), sh),
            lg: dev.new_buffer(16, sh),
            phat: dev.new_buffer(crate::wave4::phat_bytes(max_drafts), sh),
            logits_buf: None,
            logits_vocab: 0,
        }
    }

    pub(crate) fn ensure_logits_buf(
        &mut self,
        dev: &metal::Device,
        vocab: usize,
    ) -> Result<&Buffer> {
        let need = crate::eng::MMAX
            .checked_mul(vocab)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| RuntimeError::Runtime("Metal verify logits buffer overflow".into()))?;
        if self.logits_buf.is_none() || self.logits_vocab != vocab {
            self.logits_buf =
                Some(dev.new_buffer(need as u64, MTLResourceOptions::StorageModeShared));
            self.logits_vocab = vocab;
        }
        Ok(self.logits_buf.as_ref().expect("allocated above"))
    }
}

pub(crate) fn supports_phat(lmh: &crate::lmf1::Lm) -> bool {
    matches!(lmh, crate::lmf1::Lm::Stq(_) | crate::lmf1::Lm::F1(_))
}

/// Create an unwind-safe [`PendingCbGuard`] tracking Metal CBs immediately upon commit (B1/M2).
pub(crate) fn new_cb_guard<'a>(
    sink: &'a mut CbSink<'_>,
) -> PendingCbGuard<'a, TrackedCb, impl FnMut(&TrackedCb) -> CbStatus, impl FnMut(TrackedCb) + 'a> {
    let lim = cb_timeout_secs();
    let timed_out_cbs = &mut *sink.timed_out_cbs;
    PendingCbGuard::new(
        sink.health,
        move |t: &TrackedCb| t.wait(lim),
        move |t: TrackedCb| timed_out_cbs.push(t.cb),
        crate::eng::ev_release_all,
        lim,
    )
}

/// Commit ONE uncommitted CB (arming the event wait first) and drain it through the guard (B1).
pub(crate) fn commit_and_wait(cb: &CommandBufferRef, sink: &mut CbSink<'_>) -> Result<()> {
    let mut guard = new_cb_guard(sink);
    guard.push_committed(commit_tracked(cb));
    guard.finish()
}

pub(crate) fn read_u32_at(buf: &Buffer, idx: usize) -> Result<u32> {
    checked_elem_index(idx, buf.length() as usize, 4, "u32 read")?;
    // SAFETY: `idx < buf.length() / 4` verified overflow-safely above and GPU CBs completed.
    Ok(unsafe { *(buf.contents() as *const u32).add(idx) })
}

pub(crate) fn read_f32_at(buf: &Buffer, idx: usize) -> Result<f32> {
    checked_elem_index(idx, buf.length() as usize, 4, "f32 read")?;
    // SAFETY: `idx < buf.length() / 4` verified overflow-safely above and GPU CBs completed.
    Ok(unsafe { *(buf.contents() as *const f32).add(idx) })
}

/// Bounds-checked f32 slice view over a completed `StorageModeShared` Metal buffer (B3/m3).
pub(crate) fn checked_f32_slice<'a>(
    buf: &'a Buffer,
    count: usize,
    label: &str,
) -> Result<&'a [f32]> {
    checked_f32_slice_bytes(count, buf.length() as usize, label)?;
    // SAFETY: `count * 4 <= buf.length()` verified with checked arithmetic above and CBs completed.
    Ok(unsafe { std::slice::from_raw_parts(buf.contents() as *const f32, count) })
}

pub(crate) fn set_ctl_m(s: &crate::eng::Scr, c: usize, m: usize) -> Result<()> {
    let idx = c
        .checked_mul(crate::eng::CTLW)
        .and_then(|v| v.checked_add(3))
        .ok_or_else(|| RuntimeError::Runtime(format!("ctl[{c}][3] index overflow")))?;
    checked_elem_index(idx, s.ctl.length() as usize, 4, "set_ctl_m")?;
    // SAFETY: overflow-safe bounds checked above and GPU is idle before CB submission.
    unsafe {
        *(s.ctl.contents() as *mut u32).add(idx) = m as u32;
    }
    Ok(())
}

pub(crate) fn zero_toks_from(s: &crate::eng::Scr, start: usize) {
    let total = s.toks.length() as usize / 4;
    if start < total {
        // SAFETY: `start < total` and `s.toks` is shared writable memory while GPU is idle.
        unsafe {
            std::ptr::write_bytes((s.toks.contents() as *mut u32).add(start), 0, total - start);
        }
    }
}

pub(crate) fn validate_dense_logits_buf(
    model: &crate::run::Model,
    out_buf: &Buffer,
    vocab: usize,
    m: usize,
) -> Result<()> {
    let d = crate::model_cfg::global_cfg().d;
    let total = m
        .checked_mul(vocab)
        .ok_or_else(|| RuntimeError::Runtime("dense logits element count overflow".into()))?;
    checked_f32_slice_bytes(total, out_buf.length() as usize, "dense logits out_buf")?;
    let x_elems = m
        .checked_mul(d)
        .ok_or_else(|| RuntimeError::Runtime("dense logits mixed input overflow".into()))?;
    checked_f32_slice_bytes(
        x_elems,
        model.s.mixed.length() as usize,
        "dense logits s.mixed",
    )?;
    Ok(())
}

pub(crate) fn encode_dense_logits_m(
    en: &crate::eng::Enc<'_>,
    model: &crate::run::Model,
    out_buf: &Buffer,
    vocab: usize,
    m: usize,
) {
    let d = crate::model_cfg::global_cfg().d;
    if let Some((lb, sm)) = &model.hd.stq_lm {
        en.stq_dense(
            &model.s,
            lb,
            sm,
            (&model.s.mixed, 0),
            d,
            false,
            (out_buf, 0),
            vocab,
            0,
            m,
        );
    } else {
        for t in 0..m {
            en.run(
                "k_lm",
                &[
                    (&model.hd.lm_q, 0),
                    (&model.hd.lm_sb, 0),
                    (&model.s.mixed, (4 * d * t) as u64),
                    (out_buf, (4 * vocab * t) as u64),
                ],
                640,
                256,
            );
        }
    }
}

pub(crate) fn encode_lmh_greedy_m(
    eb: &ComputeCommandEncoderRef,
    model: &crate::run::Model,
    lmh: &crate::lmf1::Lm,
    out_buf: &Buffer,
    m: usize,
) {
    let d = crate::model_cfg::global_cfg().d;
    let xo: Vec<u64> = (0..m).map(|t| (4 * d * t) as u64).collect();
    let oo: Vec<u64> = (0..m).map(|t| (4 * t) as u64).collect();
    let step = if matches!(lmh, crate::lmf1::Lm::Stq(_)) {
        m.max(1)
    } else {
        crate::lmf1::mmax_lm()
    };
    for c0 in (0..m).step_by(step) {
        let c1 = (c0 + step).min(m);
        lmh.encode_m(eb, &model.s.mixed, &xo[c0..c1], out_buf, &oo[c0..c1]);
    }
}

/// Shared trunk execution: encoder A (embed, layer 0), CPU `gather_m`, encoder B (layers `1..`,
/// `mixer_m(w)`, caller-encoded tail). Under `TrunkCbPlan::Single` (RAM-resident `Q4PLES1` and
/// `ERALLM_METAL_SINGLE_CB != 0`) the gather runs first and both encoders share ONE CB; otherwise
/// the legacy `cb_a` / `cb_b` split overlaps the gather with layer 0. Always drains every CB (B1).
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_trunk_cbs<F>(
    model: &crate::run::Model,
    hist: &[u32],
    c: usize,
    pos: usize,
    w: usize,
    use_mx_dc: bool,
    sink: &mut CbSink<'_>,
    encode_tail: F,
) -> Result<()>
where
    F: FnOnce(&ComputeCommandEncoderRef, &crate::eng::Enc<'_>),
{
    let st = crate::eng::St { m: w, c };
    run_trunk_plan(
        model,
        model_trunk_plan(model),
        sink,
        |ea| {
            let ena = crate::eng::Enc::new(ea, &model.k);
            if use_mx_dc {
                ena.gdn_mx_set(crate::eng::MMAX);
            }
            ena.embed_st(&model.s, &model.hd, st);
            ena.step(&model.s, &model.layers[0], st, pos);
        },
        || {
            if w == 1 {
                crate::eng::gather(&model.ng, &model.s, hist, pos);
            } else {
                crate::eng::gather_m(&model.ng, &model.s, hist, pos, w);
            }
        },
        |eb| {
            let en = crate::eng::Enc::new(eb, &model.k);
            if use_mx_dc {
                en.gdn_mx_set(crate::eng::MMAX);
            }
            for ly in &model.layers[1..] {
                en.step(&model.s, ly, st, pos);
            }
            if use_mx_dc {
                en.gdn_mx_set(0);
            }
            en.mixer_m(&model.s, &model.hd, w);
            encode_tail(eb, &en);
        },
    )
}

/// Safe batched-prefill gate verifying compatible FP32 GDN state, enabled kernel fusion
/// (`model.k.fuse`, M-M4a), AND the required GDN prefill pipeline (M1), bound to `allocated_prefill_m`.
pub(crate) fn batch_prefill_unmet(
    model: &crate::run::Model,
    allocated_prefill_m: usize,
    has_gdn_prefill_pipeline: bool,
) -> Option<&'static str> {
    let layers_ok = model.layers.iter().all(|l| {
        l.stq_pe.is_some()
            && (l.stq_gdn.is_some() || l.stq_attn.is_some())
            && l.rtr.as_ref().is_some_and(|r| r.bits == 16)
    });
    batched_prefill_unmet(
        allocated_prefill_m,
        model.k.mega.is_some(),
        layers_ok,
        model.k.fuse,
        model.k.gdn.as_ref().map(|g| g.0.as_str()),
        has_gdn_prefill_pipeline,
    )
}

pub(crate) fn can_batch_prefill_safe(
    model: &crate::run::Model,
    allocated_prefill_m: usize,
    has_gdn_prefill_pipeline: bool,
) -> bool {
    batch_prefill_unmet(model, allocated_prefill_m, has_gdn_prefill_pipeline).is_none()
}

/// Loaded-model Wave 6A/6E batch-prefill guard (refuses token-by-token `en.step` degradation).
pub(crate) fn w6_batch_gate(
    model: &crate::run::Model,
    allocated_prefill_m: usize,
    has_gdn_prefill_pipeline: bool,
) -> Result<()> {
    let unmet = batch_prefill_unmet(model, allocated_prefill_m, has_gdn_prefill_pipeline);
    let run_m = model.s.prefill_rows.max(allocated_prefill_m);
    crate::wave2::w6_require_batch(&model.s.w6cfg, run_m, unmet).map_err(RuntimeError::Config)?;
    crate::qsa::wave6e::w6e_batch_gate(model.s.w6e.on, unmet).map_err(RuntimeError::Config)?;
    crate::gdn_wy::w6g_batch_gate(model.s.w6g_gdn.on, unmet).map_err(RuntimeError::Config)?;
    crate::mps_pf::w6i_batch_gate(model.s.mps_pf_on, unmet).map_err(RuntimeError::Config)
}

/// Loaded-model Wave 6A/6C/6D/6E/6G gate run inside `verify_loaded_model_and_ple` (before `Ready`).
pub(crate) fn w6_open_gate(
    model: &crate::run::Model,
    has_gdn_prefill_pipeline: bool,
) -> Result<()> {
    w6_batch_gate(model, crate::prefill::prefill_m(), has_gdn_prefill_pipeline)?;
    let unmet = batch_prefill_unmet(model, crate::prefill::prefill_m(), has_gdn_prefill_pipeline);
    crate::hc2m16::w6c_open_gate(model, unmet).map_err(RuntimeError::Config)?;
    crate::qsa::wave6e::w6e_open_gate(model, unmet).map_err(RuntimeError::Config)?;
    crate::gdn_wy::w6g_open_gate(model, unmet).map_err(RuntimeError::Config)
}

/// Non-STQ checkpoint preflight from store metadata (pinned `w6d` + `hc_pf`) before profile inspection.
pub(crate) fn w6_preflight_store(
    store: &crate::st::Store,
    w6d: crate::stq_kern::wave6d_cfg::Wave6dCfg,
    hc_pf: bool,
) -> Result<()> {
    let stq = crate::eng::is_stq_store(store);
    let get = crate::stq_kern::wave6d_cfg::pinned_env(w6d);
    crate::wave2::w6_preflight_stq(get, stq).map_err(RuntimeError::Config)?;
    crate::hc2m16::w6c_preflight_stq(hc_pf, stq).map_err(RuntimeError::Config)
}

fn prefill_batched_range(
    model: &crate::run::Model,
    mtp: Option<&crate::mtp::Mtp>,
    prompt: &[u32],
    start: usize,
    allocated_prefill_m: usize,
    sink: &mut CbSink<'_>,
) -> Result<()> {
    let p = prompt.len();
    let chunk_m = allocated_prefill_m;
    let (chunks, sched, gdn_sync) = model.s.plan_prefill(start, p, chunk_m);
    let mut last_mc = 1usize;
    for (&(pos, mc), &(in_cs, out_cs)) in chunks.iter().zip(&sched) {
        last_mc = mc;
        crate::eng::gather_m(&model.ng, &model.s, prompt, pos, mc);
        let mut res = Ok(());
        metal::objc::rc::autoreleasepool(|| {
            let cb = model.q.new_command_buffer();
            let en = crate::eng::Enc::new_cb(cb, &model.k);
            en.embed_st(&model.s, &model.hd, crate::eng::St { m: mc, c: pos });
            for ly in &model.layers {
                en.prefill_layer(&model.s, ly, pos, mc, in_cs, out_cs);
            }
            if let Some(mt) = mtp {
                let mc_mtp = (p - 1).saturating_sub(pos).min(mc);
                if mc_mtp > 0 {
                    mt.encode_prefill(
                        &en,
                        &model.s,
                        &model.hd,
                        (&model.s.toks, 4 * (pos as u64 + 1)),
                        pos,
                        mc_mtp,
                    );
                }
            }
            en.finish();
            res = commit_and_wait(cb, sink);
        });
        res?;
    }
    if crate::prefill::prefill_tail_needed(gdn_sync, last_mc) {
        let mut res = Ok(());
        metal::objc::rc::autoreleasepool(|| {
            let cb = model.q.new_command_buffer();
            let e = crate::eng::step_encoder(cb);
            let en = crate::eng::Enc::new(e, &model.k);
            en.prefill_tail(&model.s, &model.layers, gdn_sync, last_mc);
            e.end_encoding();
            res = commit_and_wait(cb, sink);
        });
        res?;
    }
    Ok(())
}

/// Prefill prompt range `[start..prompt.len())` leaving main state at `L = prompt.len()`,
/// `s.h[0] = h_{L-1}`, and optional `mt.layer` prefix-pure at `[0..L-1)`.
pub(crate) fn prefill_prefix_pure(
    model: &crate::run::Model,
    mtp: Option<&crate::mtp::Mtp>,
    prompt: &[u32],
    start: usize,
    allocated_prefill_m: usize,
    has_gdn_prefill_pipeline: bool,
    sink: &mut CbSink<'_>,
) -> Result<()> {
    let p = prompt.len();
    if start >= p {
        return Ok(());
    }
    if start > 0 {
        if let Some(mt) = mtp {
            let mut res = Ok(());
            metal::objc::rc::autoreleasepool(|| {
                let cb = model.q.new_command_buffer();
                let e = crate::eng::step_encoder(cb);
                let en = crate::eng::Enc::new(e, &model.k);
                mt.encode_st(
                    &en,
                    &model.s,
                    &model.hd,
                    (&model.s.toks, 4 * start as u64),
                    crate::eng::St { m: 1, c: start - 1 },
                    start - 1,
                );
                e.end_encoding();
                res = commit_and_wait(cb, sink);
            });
            res?;
        }
    }
    if p - start > 1 {
        // Last-line guard: Wave 6A never degrades to the token-by-token loop below (open rejects it).
        w6_batch_gate(model, allocated_prefill_m, has_gdn_prefill_pipeline)?;
        if can_batch_prefill_safe(model, allocated_prefill_m, has_gdn_prefill_pipeline) {
            return prefill_batched_range(model, mtp, prompt, start, allocated_prefill_m, sink);
        }
    }
    for c in start..p {
        crate::eng::gather(&model.ng, &model.s, prompt, c);
        let mut res = Ok(());
        metal::objc::rc::autoreleasepool(|| {
            let cb = model.q.new_command_buffer();
            let e = crate::eng::step_encoder(cb);
            let en = crate::eng::Enc::new(e, &model.k);
            let st = crate::eng::St { m: 1, c };
            en.embed_st(&model.s, &model.hd, st);
            for ly in &model.layers {
                en.step(&model.s, ly, st, c);
            }
            if c + 1 < p {
                if let Some(mt) = mtp {
                    mt.encode_st(
                        &en,
                        &model.s,
                        &model.hd,
                        (&model.s.toks, 4 * (c as u64 + 1)),
                        st,
                        c,
                    );
                }
            }
            e.end_encoding();
            res = commit_and_wait(cb, sink);
        });
        res?;
    }
    Ok(())
}

/// Evaluate the final head on preserved `s.h[0]` (read-only on `s.h[0]`).
pub(crate) fn eval_head_from_h0(
    model: &crate::run::Model,
    pos_out: usize,
    mode: StepMode,
    vocab: usize,
    sink: &mut CbSink<'_>,
) -> Result<(Option<u32>, Option<Vec<f32>>)> {
    let greedy = mode == StepMode::Greedy;
    if !greedy {
        checked_f32_slice_bytes(vocab, model.s.lg.length() as usize, "eval_head s.lg")?;
    }
    let mut res = Ok(());
    metal::objc::rc::autoreleasepool(|| {
        let cb = model.q.new_command_buffer();
        let e = crate::eng::step_encoder(cb);
        let en = crate::eng::Enc::new(e, &model.k);
        en.mixer(&model.s, &model.hd);
        if greedy {
            if let Some(l) = &model.lmh {
                l.encode(e, &model.s.mixed, 0, &model.s.toks, 4 * pos_out as u64);
            } else {
                en.logits(&model.s, &model.hd);
                en.argmax(&model.s, pos_out);
            }
        } else {
            en.logits(&model.s, &model.hd);
        }
        e.end_encoding();
        res = commit_and_wait(cb, sink);
    });
    res?;
    if greedy {
        let tok = read_u32_at(&model.s.toks, pos_out)?;
        crate::ple::validate_token(tok, vocab, "MetalStepDevice head")
            .map_err(RuntimeError::Runtime)?;
        Ok((Some(tok), None))
    } else {
        let lg = checked_f32_slice(&model.s.lg, vocab, "eval_head s.lg")?;
        Ok((None, Some(lg.to_vec())))
    }
}

/// Read up to `n` drafts `sp[sp_d1_idx + k]` (and confidences `phat[k]`), stopping at the first out-of-vocab draft.
pub(crate) fn read_drafts_and_phat(
    bufs: &MetalSpecBuffers,
    sp_d1_idx: usize,
    n: usize,
    use_phat: bool,
    vocab: usize,
) -> Result<(Vec<u32>, Vec<f32>)> {
    let mut drafts = Vec::with_capacity(n);
    let mut probs = Vec::with_capacity(n);
    for k in 0..n {
        let d = read_u32_at(&bufs.sp, sp_d1_idx + k)?;
        if (d as usize) >= vocab {
            break;
        }
        drafts.push(d);
        if use_phat {
            probs.push(read_f32_at(&bufs.phat, k)?.clamp(0.0, 1.0));
        }
    }
    Ok((drafts, probs))
}

/// ADR-0003 Wave 4: encode MTP drafts `d3..=dn` after `d2` ran on control block `c2` (pos hint `pos2`). `d_k` feeds
/// `d_{k-1}` (`sp[sp_d1 + k - 2]`) and the previous MTP pre-mixer hidden (`s.h` row 0) through the MTP layer on a
/// reserved tail block holding `ctl[c2]` with `pos + k - 2` (KV row / RoPE `pos' + k - 2`; `ctl[c2]` untouched),
/// then writes `sp[sp_d1 + k - 1]` and `phat[k - 1]`. No-op for `n <= 2`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_chain_tail(
    e: &ComputeCommandEncoderRef,
    en: &crate::eng::Enc<'_>,
    model: &crate::run::Model,
    mt: &crate::mtp::Mtp,
    lmh: &crate::lmf1::Lm,
    bufs: &MetalSpecBuffers,
    (sp_d1, c2, pos2): (usize, usize, usize),
    n: usize,
) {
    let use_phat = supports_phat(lmh);
    for k in 3..=n {
        let blk = en.w4_chain_ctl(&model.s, c2, k);
        let (src, dst, ph) = crate::wave4::chain_io(sp_d1, k);
        mt.encode_st(
            en,
            &model.s,
            &model.hd,
            (&bufs.sp, (4 * src) as u64),
            crate::eng::St { m: 1, c: blk },
            pos2 + k - 2,
        );
        mt.mixer(en, &model.s, 1);
        lmh.encode_draft(e, &model.s.mixed, 0, &bufs.sp, (4 * dst) as u64);
        if use_phat {
            lmh.encode_phat(e, &bufs.phat, (4 * ph) as u64);
        }
    }
}

/// Host-path drafts `d1..=dn` into `sp[12..12 + n)`: `d1` from the MTP mixer, `d2` on block `next_c` (`n >= 2`),
/// `d3..` via [`encode_chain_tail`].
fn encode_draft_chain(
    e: &ComputeCommandEncoderRef,
    en: &crate::eng::Enc<'_>,
    model: &crate::run::Model,
    mt: &crate::mtp::Mtp,
    bufs: &MetalSpecBuffers,
    next_c_pos: (usize, usize),
    n: usize,
) {
    let (next_c, next_pos) = next_c_pos;
    let lmh = model.lmh.as_ref().expect("lmh checked");
    let use_phat = supports_phat(lmh);
    let d1 = crate::wave4::SP_HOST_D1;
    mt.mixer(en, &model.s, 1);
    lmh.encode_draft(e, &model.s.mixed, 0, &bufs.sp, (4 * d1) as u64);
    if use_phat {
        lmh.encode_phat(e, &bufs.phat, 0);
    }
    if n >= 2 {
        let (src, dst, ph) = crate::wave4::chain_io(d1, 2);
        mt.encode_st(
            en,
            &model.s,
            &model.hd,
            (&bufs.sp, (4 * src) as u64),
            crate::eng::St { m: 1, c: next_c },
            next_pos,
        );
        mt.mixer(en, &model.s, 1);
        lmh.encode_draft(e, &model.s.mixed, 0, &bufs.sp, (4 * dst) as u64);
        if use_phat {
            lmh.encode_phat(e, &bufs.phat, (4 * ph) as u64);
        }
    }
    encode_chain_tail(e, en, model, mt, lmh, bufs, (d1, next_c, next_pos), n);
}

/// Seed MTP layer KV and optional initial drafts `d1..dn` (`n <= ERALLM_METAL_MTP_MAX_DRAFTS`, default 2) +
/// confidences from preserved `s.h[0]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn ensure_mtp_seeded(
    model: &crate::run::Model,
    mt: &crate::mtp::Mtp,
    bufs: &MetalSpecBuffers,
    state: &mut MxDcState,
    last_token: u32,
    vocab: usize,
    want_drafts: bool,
    want_d2: bool,
    sink: &mut CbSink<'_>,
) -> Result<(Vec<u32>, Vec<f32>)> {
    if state.mtp_seed == MtpSeedState::Ready {
        return Ok((Vec::new(), Vec::new()));
    }
    let need_layer = state.mtp_seed == MtpSeedState::NeedsLayerAndDraft;
    if !need_layer && !want_drafts {
        return Ok((Vec::new(), Vec::new()));
    }
    if need_layer {
        if state.c == 0 || state.pos == 0 {
            return Err(RuntimeError::Runtime("MTP seed called at pos=0".into()));
        }
        crate::run::put(&bufs.sp, crate::wave4::SP_SEED_ANCHOR, &[last_token]);
    }
    let can_draft = want_drafts && model.lmh.is_some();
    let n = crate::wave4::host_draft_count(
        state.adapt.active_max(),
        want_d2,
        state.c,
        state.pos,
        crate::eng::tmax(),
        crate::eng::nslot(),
    );
    let use_phat = model.lmh.as_ref().is_some_and(supports_phat);
    let mut res = Ok(());
    metal::objc::rc::autoreleasepool(|| {
        let cb = model.q.new_command_buffer();
        let e = crate::eng::step_encoder(cb);
        let en = crate::eng::Enc::new(e, &model.k);
        if need_layer {
            mt.encode_st(
                &en,
                &model.s,
                &model.hd,
                (&bufs.sp, (4 * crate::wave4::SP_SEED_ANCHOR) as u64),
                crate::eng::St {
                    m: 1,
                    c: state.c - 1,
                },
                state.pos - 1,
            );
        }
        if can_draft {
            encode_draft_chain(e, &en, model, mt, bufs, (state.c, state.pos), n);
        }
        e.end_encoding();
        res = commit_and_wait(cb, sink);
    });
    res?;
    if !can_draft {
        state.mtp_seed = MtpSeedState::NeedsDraftOnly;
        state.clear_cached_drafts();
        return Ok((Vec::new(), Vec::new()));
    }
    state.mtp_seed = MtpSeedState::Ready;
    state.clear_cached_drafts();
    let out = read_drafts_and_phat(bufs, crate::wave4::SP_HOST_D1, n, use_phat, vocab)?;
    state.last_mtp_drafts = out.0.len();
    Ok(out)
}

/// Compact `cb_mtp` refresh after CPU rejection sampling or host-commit verify:
/// `mt.encode_st(m=A, c=prev_c)` + `copy_h_row_to_0(A - 1)` + optional `n`-draft chain (default `n = 2`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_cb_mtp_refresh(
    model: &crate::run::Model,
    mt: &crate::mtp::Mtp,
    bufs: &MetalSpecBuffers,
    max_drafts: usize,
    prev_c: usize,
    prev_pos: usize,
    new_c: usize,
    new_pos: usize,
    emitted: &[u32],
    vocab: usize,
    want_drafts: bool,
    sink: &mut CbSink<'_>,
) -> Result<(Vec<u32>, Vec<f32>)> {
    let accepted = emitted.len();
    crate::run::put(&bufs.sp, crate::wave4::SP_EMITTED, emitted);
    let can_draft = want_drafts && model.lmh.is_some();
    let (tmax, nslot) = (crate::eng::tmax(), crate::eng::nslot());
    let n = crate::wave4::host_draft_count(max_drafts, true, new_c, new_pos, tmax, nslot);
    let use_phat = model.lmh.as_ref().is_some_and(supports_phat);
    let mut res = Ok(());
    metal::objc::rc::autoreleasepool(|| {
        let cb = model.q.new_command_buffer();
        let e = crate::eng::step_encoder(cb);
        let en = crate::eng::Enc::new(e, &model.k);
        let src = (&*bufs.sp, (4 * crate::wave4::SP_EMITTED) as u64);
        let st = crate::eng::St {
            m: accepted,
            c: prev_c,
        };
        mt.encode_st(&en, &model.s, &model.hd, src, st, prev_pos);
        en.copy_h_row_to_0(&model.s, accepted - 1);
        if can_draft {
            encode_draft_chain(e, &en, model, mt, bufs, (new_c, new_pos), n);
        }
        e.end_encoding();
        res = commit_and_wait(cb, sink);
    });
    res?;
    if !can_draft {
        return Ok((Vec::new(), Vec::new()));
    }
    read_drafts_and_phat(bufs, crate::wave4::SP_HOST_D1, n, use_phat, vocab)
}
