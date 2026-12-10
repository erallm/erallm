//! macOS Metal unified `MxDc` (`w in 1..=6`), compatible width-2 MTP (`w = 2` on non-MxDc /
//! FP16-GDN / `r1`), serial `w = 1`, and `temperature > 0` speculative rejection sampling.

use erallm_runtime::engine::{SpecController, SpecStepOutcome};
use erallm_runtime::{Result, RuntimeError, StepMode, StepOutput};

use super::rank2::{model_trunk_plan, run_trunk_plan};
use super::spec_exec::{
    checked_f32_slice, encode_dense_logits_m, encode_lmh_greedy_m, read_drafts_and_phat,
    read_u32_at, run_cb_mtp_refresh, run_trunk_cbs, set_ctl_m, supports_phat,
    validate_dense_logits_buf, CbSink, MetalSpecBuffers, MtpSeedState, MxDcState,
};

pub(crate) fn check_layer0_no_ple(model: &crate::run::Model) -> Result<()> {
    if model.layers[0].ple.is_some() {
        return Err(RuntimeError::Runtime(
            "MetalStepDevice cb_a / gather overlap requires layer 0 without PLE".into(),
        ));
    }
    Ok(())
}

fn argmax_f32(row: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in row.iter().enumerate() {
        if v.is_finite() && v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as u32
}

/// Consume the exact pure-PLD provenance bit set by `SpecSessionEngine::decode_unified_greedy`
/// (`mtp_drafted == 0 && pld_drafted > 0` under `ERALLM_METAL_PLD_SOTA=1`). When true,
/// `run_mx_greedy_fused_mtp` still syncs MTP KV across all `w` tokens (`mt.encode_st`) while capping
/// next-step drafting at `n = 1` (`d1` only) and skipping MTP-depth adaptation on that pure-PLD step.
pub(crate) fn take_pld_copy_round(state: &mut MxDcState) -> bool {
    state.pld_sota && std::mem::take(&mut state.next_verify_pure_pld)
}

/// Unified `MxDc` greedy speculative verify step (`w in 2..=6`).
pub(crate) fn run_mx_greedy_spec(
    model: &crate::run::Model,
    mtp: Option<&crate::mtp::Mtp>,
    bufs: &mut MetalSpecBuffers,
    state: &mut MxDcState,
    cand: &[u32],
    vocab: usize,
    sink: &mut CbSink<'_>,
) -> Result<SpecStepOutcome> {
    check_layer0_no_ple(model)?;
    let w = cand.len();
    let (c, pos) = (state.c, state.pos);
    crate::ple::validate_tokens(cand, vocab, "MetalStepDevice MxDc greedy")
        .map_err(RuntimeError::Runtime)?;
    crate::run::put(&model.s.toks, pos, cand);
    set_ctl_m(&model.s, c, w)?;
    state.hist.extend_from_slice(cand);

    let pld_copy = take_pld_copy_round(state);
    let max_drafts = if pld_copy {
        1
    } else {
        state.adapt.active_max()
    };
    let res = if let (Some(mt), Some(lmh)) = (mtp, model.lmh.as_ref()) {
        let mtp_qsa_active = crate::qsa::qsa_on()
            && matches!(&mt.layer.mix, crate::eng::Mix::Attn { ix: Some(_), .. });
        if mtp_qsa_active
            && crate::wave4::fused_tail_crosses_qsa_boundary(
                max_drafts,
                pos,
                w,
                crate::qsa::topk(),
                state.adapt.is_enabled(),
            )
        {
            run_mx_greedy_host_commit(model, mtp, bufs, state, max_drafts, cand, vocab, sink)
        } else {
            run_mx_greedy_fused_mtp(model, mt, lmh, bufs, state, max_drafts, w, vocab, sink)
        }
    } else {
        run_mx_greedy_host_commit(model, mtp, bufs, state, max_drafts, cand, vocab, sink)
    };
    match &res {
        Ok(outcome) => {
            if pld_copy {
                state.last_mtp_drafts = outcome.drafts.len();
            } else {
                state.observe_verify_round(w, outcome.emitted.len(), outcome.drafts.len());
            }
        }
        Err(_) => state.hist.truncate(pos),
    }
    res
}

#[allow(clippy::too_many_arguments)]
fn run_mx_greedy_fused_mtp(
    model: &crate::run::Model,
    mt: &crate::mtp::Mtp,
    lmh: &crate::lmf1::Lm,
    bufs: &MetalSpecBuffers,
    state: &mut MxDcState,
    max_drafts: usize,
    w: usize,
    vocab: usize,
    sink: &mut CbSink<'_>,
) -> Result<SpecStepOutcome> {
    let (c, pos) = (state.c, state.pos);
    let st = crate::eng::St { m: w, c };
    let h_tgs = crate::model_cfg::global_cfg().h_tgs256();
    let ctl_off = (4 * crate::eng::CTLW * c) as u64;
    let ctl_next = (4 * crate::eng::CTLW * (c + 1)) as u64;
    let use_phat = supports_phat(lmh);
    // ADR-0003 Wave 4/5: drafts d1..dn (default n = 2; n = 1 skips d2; n > 2 clamped so MTP KV rows stay < tmax).
    let n = crate::wave4::fused_draft_count(
        max_drafts,
        c,
        pos,
        w,
        crate::eng::tmax(),
        crate::eng::nslot(),
    );

    run_trunk_cbs(model, &state.hist, c, pos, w, true, sink, |eb, en| {
        encode_lmh_greedy_m(eb, model, lmh, &bufs.sp, w);
        mt.encode_st(en, &model.s, &model.hd, (&bufs.sp, 0), st, pos);
        en.run(
            "k_mtp_selx",
            &[
                (&model.s.ctl, ctl_off),
                (&model.s.toks, 0),
                (&bufs.sp, 0),
                (&model.s.h, 0),
            ],
            h_tgs,
            256,
        );
        mt.mixer(en, &model.s, 1);
        lmh.encode_draft(eb, &model.s.mixed, 0, &bufs.sp, 4 * crate::eng::MMAX as u64);
        if use_phat {
            lmh.encode_phat(eb, &bufs.phat, 0);
        }
        en.run(
            "k_acceptx",
            &[
                (&model.s.ctl, ctl_off),
                (&model.s.toks, 0),
                (&bufs.sp, 0),
                (&bufs.lg, 0),
            ],
            1,
            32,
        );
        if n < 2 {
            return;
        }
        mt.encode_st(
            en,
            &model.s,
            &model.hd,
            (&bufs.sp, 4 * crate::eng::MMAX as u64),
            crate::eng::St { m: 1, c: c + 1 },
            pos + w,
        );
        mt.mixer(en, &model.s, 1);
        lmh.encode_draft(
            eb,
            &model.s.mixed,
            0,
            &bufs.sp,
            4 * (crate::eng::MMAX as u64 + 1),
        );
        if use_phat {
            lmh.encode_phat(eb, &bufs.phat, 4);
        }
        en.run(
            "k_draft2x",
            &[(&model.s.ctl, ctl_next), (&model.s.toks, 0), (&bufs.sp, 0)],
            1,
            32,
        );
        // d3..dn on reserved ctl blocks at pos' + k - 2 (pos' = ctl[c + 1].pos from k_acceptx; host bound pos + w).
        let chain = (crate::eng::MMAX, c + 1, pos + w);
        super::spec_exec::encode_chain_tail(eb, en, model, mt, lmh, bufs, chain, n);
    })?;

    let accepted = read_u32_at(&bufs.lg, 0)? as usize;
    let new_pos = read_u32_at(&model.s.ctl, (c + 1) * crate::eng::CTLW)? as usize;
    if accepted == 0 || accepted > w || new_pos != pos + accepted {
        return Err(RuntimeError::Runtime(format!(
            "MxDc fused greedy invalid commit (A={accepted}, w={w}, pos={pos}, new_pos={new_pos})"
        )));
    }
    let mut emitted = Vec::with_capacity(accepted);
    for k in 0..accepted {
        emitted.push(read_u32_at(&bufs.sp, k)?);
    }
    crate::ple::validate_tokens(&emitted, vocab, "MetalStepDevice MxDc emitted")
        .map_err(RuntimeError::Runtime)?;
    let (drafts, probs) = read_drafts_and_phat(bufs, crate::eng::MMAX, n, use_phat, vocab)?;
    state.hist.truncate(new_pos);
    state.c = c + 1;
    state.pos = new_pos;
    state.mtp_seed = MtpSeedState::Ready;
    Ok(SpecStepOutcome {
        emitted,
        drafts,
        probs,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_mx_greedy_host_commit(
    model: &crate::run::Model,
    mtp: Option<&crate::mtp::Mtp>,
    bufs: &mut MetalSpecBuffers,
    state: &mut MxDcState,
    max_drafts: usize,
    cand: &[u32],
    vocab: usize,
    sink: &mut CbSink<'_>,
) -> Result<SpecStepOutcome> {
    let w = cand.len();
    let (c, pos) = (state.c, state.pos);
    let use_lmh = model.lmh.is_some();
    let logits_buf = if use_lmh {
        None
    } else {
        let lb = bufs.ensure_logits_buf(&model.dev, vocab)?.clone();
        validate_dense_logits_buf(model, &lb, vocab, w)?;
        Some(lb)
    };
    run_trunk_cbs(model, &state.hist, c, pos, w, true, sink, |eb, en| {
        if let Some(lmh) = &model.lmh {
            encode_lmh_greedy_m(eb, model, lmh, &bufs.sp, w);
        } else {
            encode_dense_logits_m(en, model, logits_buf.as_ref().expect("allocated"), vocab, w);
        }
    })?;

    let mut greedy = Vec::with_capacity(w);
    if use_lmh {
        for k in 0..w {
            greedy.push(read_u32_at(&bufs.sp, k)?);
        }
    } else {
        let lb = logits_buf.as_ref().expect("allocated");
        let total = w
            .checked_mul(vocab)
            .ok_or_else(|| RuntimeError::Runtime("host commit logits size overflow".into()))?;
        let flat = checked_f32_slice(lb, total, "host commit logits")?;
        for k in 0..w {
            greedy.push(argmax_f32(&flat[k * vocab..(k + 1) * vocab]));
        }
    }
    crate::ple::validate_tokens(&greedy, vocab, "MetalStepDevice PLD greedy")
        .map_err(RuntimeError::Runtime)?;
    let accepted = SpecController::count_accepted(cand, &greedy);
    let emitted = greedy[..accepted].to_vec();
    let (new_c, new_pos) = (c + 1, pos + accepted);
    model.s.set_ctl_v(new_c, new_pos, (3 + accepted) as u32);

    // M2: Do NOT publish updated `state.c` / `state.pos` until fallible MTP refresh succeeds.
    let (drafts, probs, next_seed) = if let Some(mt) = mtp {
        let want_drafts = use_lmh;
        let (d, p) = run_cb_mtp_refresh(
            model,
            mt,
            bufs,
            max_drafts,
            c,
            pos,
            new_c,
            new_pos,
            &emitted,
            vocab,
            want_drafts,
            sink,
        )?;
        let seed = if want_drafts {
            MtpSeedState::Ready
        } else {
            MtpSeedState::NeedsDraftOnly
        };
        (d, p, seed)
    } else {
        (Vec::new(), Vec::new(), state.mtp_seed)
    };
    state.hist.truncate(new_pos);
    state.c = new_c;
    state.pos = new_pos;
    state.mtp_seed = next_seed;
    Ok(SpecStepOutcome {
        emitted,
        drafts,
        probs,
    })
}

/// Compatible width-2 MTP greedy verify step (`w = 2`) for non-MxDc / FP16-GDN / `r1` / DC-off
/// configurations using `k_gdn_step_m2` + `k_mtp_sel` + `k_accept` (M4).
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_mtp2_spec(
    model: &crate::run::Model,
    mt: &crate::mtp::Mtp,
    lmh: &crate::lmf1::Lm,
    bufs: &MetalSpecBuffers,
    state: &mut MxDcState,
    anchor: u32,
    draft1: u32,
    vocab: usize,
    sink: &mut CbSink<'_>,
) -> Result<SpecStepOutcome> {
    check_layer0_no_ple(model)?;
    let (c, pos) = (state.c, state.pos);
    let cand = [anchor, draft1];
    crate::ple::validate_tokens(&cand, vocab, "MetalStepDevice MTP2 greedy")
        .map_err(RuntimeError::Runtime)?;
    crate::run::put(&model.s.toks, pos, &cand);
    state.hist.extend_from_slice(&cand);
    let st = crate::eng::St { m: 2, c };
    let h_tgs = crate::model_cfg::global_cfg().h_tgs256();
    let ctl_off = (4 * crate::eng::CTLW * c) as u64;

    if let Err(err) = run_trunk_cbs(model, &state.hist, c, pos, 2, false, sink, |eb, en| {
        encode_lmh_greedy_m(eb, model, lmh, &bufs.sp, 2);
        mt.encode_st(en, &model.s, &model.hd, (&bufs.sp, 0), st, pos);
        en.run(
            "k_mtp_sel",
            &[
                (&model.s.ctl, ctl_off),
                (&model.s.toks, 0),
                (&bufs.sp, 0),
                (&model.s.h, 0),
            ],
            h_tgs,
            256,
        );
        mt.mixer(en, &model.s, 1);
        lmh.encode_draft(eb, &model.s.mixed, 0, &bufs.sp, 8);
        en.run(
            "k_accept",
            &[
                (&model.s.ctl, ctl_off),
                (&model.s.toks, 0),
                (&bufs.sp, 0),
                (&bufs.lg, 0),
            ],
            1,
            32,
        );
    }) {
        state.hist.truncate(pos);
        return Err(err);
    }

    let accepted = read_u32_at(&bufs.lg, 0)? as usize;
    let new_pos = read_u32_at(&model.s.ctl, (c + 1) * crate::eng::CTLW)? as usize;
    if !(1..=2).contains(&accepted) || new_pos != pos + accepted {
        state.hist.truncate(pos);
        return Err(RuntimeError::Runtime(format!(
            "MTP2 invalid commit (A={accepted}, pos={pos}, new_pos={new_pos})"
        )));
    }
    let mut emitted = Vec::with_capacity(accepted);
    for k in 0..accepted {
        emitted.push(read_u32_at(&bufs.sp, k)?);
    }
    crate::ple::validate_tokens(&emitted, vocab, "MetalStepDevice MTP2 emitted")
        .map_err(RuntimeError::Runtime)?;
    let next_d1 = read_u32_at(&bufs.sp, 2)?;
    let drafts = if (next_d1 as usize) < vocab {
        vec![next_d1]
    } else {
        Vec::new()
    };
    state.hist.truncate(new_pos);
    state.c = c + 1;
    state.pos = new_pos;
    state.mtp_seed = MtpSeedState::Ready;
    state.last_mtp_drafts = drafts.len();
    Ok(SpecStepOutcome {
        emitted,
        drafts,
        probs: Vec::new(),
    })
}

/// Serial `w = 1` greedy step on unified `MxDc`, keeping optional MTP KV warm without draft head.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_mx_greedy_serial(
    model: &crate::run::Model,
    mtp: Option<&crate::mtp::Mtp>,
    bufs: &MetalSpecBuffers,
    state: &mut MxDcState,
    last_token: u32,
    vocab: usize,
    keep_mtp_kv: bool,
    sink: &mut CbSink<'_>,
) -> Result<u32> {
    check_layer0_no_ple(model)?;
    let (c, pos) = (state.c, state.pos);
    crate::run::put(&model.s.toks, pos, &[last_token]);
    set_ctl_m(&model.s, c, 1)?;
    state.hist.push(last_token);
    let st = crate::eng::St { m: 1, c };

    let res = run_trunk_cbs(model, &state.hist, c, pos, 1, true, sink, |eb, en| {
        let tok_src: (&metal::BufferRef, u64) = if let Some(l) = &model.lmh {
            l.encode(eb, &model.s.mixed, 0, &bufs.sp, 0);
            (&bufs.sp, 0)
        } else {
            en.logits(&model.s, &model.hd);
            en.argmax(&model.s, pos + 1);
            (&model.s.toks, 4 * (pos as u64 + 1))
        };
        if keep_mtp_kv {
            if let Some(mt) = mtp {
                mt.encode_st(en, &model.s, &model.hd, tok_src, st, pos);
            }
        }
    });
    if let Err(err) = res {
        state.hist.truncate(pos);
        return Err(err);
    }
    let tok = if model.lmh.is_some() {
        read_u32_at(&bufs.sp, 0)?
    } else {
        read_u32_at(&model.s.toks, pos + 1)?
    };
    crate::ple::validate_token(tok, vocab, "MetalStepDevice MxDc serial")
        .map_err(RuntimeError::Runtime)?;
    model.s.set_ctl_v(c + 1, pos + 1, 4);
    state.c = c + 1;
    state.pos = pos + 1;
    state.clear_cached_drafts();
    if keep_mtp_kv && mtp.is_some() {
        state.mtp_seed = MtpSeedState::NeedsDraftOnly;
    }
    Ok(tok)
}

/// Serial `w = 1` full-logits step on unified `MxDc` so `remaining == 1` / `Ok(None)` fallback
/// replays pending delayed-commit GDN factors cleanly with zero drift.
pub(crate) fn run_mx_logits_serial(
    model: &crate::run::Model,
    state: &mut MxDcState,
    last_token: u32,
    vocab: usize,
    has_mtp: bool,
    sink: &mut CbSink<'_>,
) -> Result<Vec<f32>> {
    check_layer0_no_ple(model)?;
    let _ = checked_f32_slice(&model.s.lg, vocab, "MxDc serial s.lg")?;
    let (c, pos) = (state.c, state.pos);
    crate::run::put(&model.s.toks, pos, &[last_token]);
    set_ctl_m(&model.s, c, 1)?;
    state.hist.push(last_token);
    if let Err(err) = run_trunk_cbs(model, &state.hist, c, pos, 1, true, sink, |_, en| {
        en.logits(&model.s, &model.hd);
    }) {
        state.hist.truncate(pos);
        return Err(err);
    }
    let lg = checked_f32_slice(&model.s.lg, vocab, "MxDc serial s.lg")?.to_vec();
    model.s.set_ctl_v(c + 1, pos + 1, 4);
    state.c = c + 1;
    state.pos = pos + 1;
    state.clear_cached_drafts();
    state.mtp_seed = if has_mtp {
        MtpSeedState::NeedsLayerAndDraft
    } else {
        MtpSeedState::Ready
    };
    Ok(lg)
}

/// Multi-row `w in 2..=6` speculative logits verify + closure-driven rejection sampling commit on `MxDc`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_mx_sampled_spec<F>(
    model: &crate::run::Model,
    mtp: Option<&crate::mtp::Mtp>,
    bufs: &mut MetalSpecBuffers,
    state: &mut MxDcState,
    cand: &[u32],
    vocab: usize,
    sink: &mut CbSink<'_>,
    sample: F,
) -> Result<SpecStepOutcome>
where
    F: FnOnce(&[f32]) -> Result<(Vec<u32>, bool)>,
{
    check_layer0_no_ple(model)?;
    let w = cand.len();
    let (c, pos) = (state.c, state.pos);
    crate::ple::validate_tokens(cand, vocab, "MetalStepDevice sampled spec")
        .map_err(RuntimeError::Runtime)?;
    let logits_buf = bufs.ensure_logits_buf(&model.dev, vocab)?.clone();
    validate_dense_logits_buf(model, &logits_buf, vocab, w)?;
    crate::run::put(&model.s.toks, pos, cand);
    set_ctl_m(&model.s, c, w)?;
    state.hist.extend_from_slice(cand);

    if let Err(err) = run_trunk_cbs(model, &state.hist, c, pos, w, true, sink, |_, en| {
        encode_dense_logits_m(en, model, &logits_buf, vocab, w);
    }) {
        state.hist.truncate(pos);
        return Err(err);
    }

    let total_logits = w
        .checked_mul(vocab)
        .ok_or_else(|| RuntimeError::Runtime("sampled spec logits size overflow".into()))?;
    let flat_logits = checked_f32_slice(&logits_buf, total_logits, "sampled spec logits")?;
    let (tokens, allow_next_drafts) = match sample(flat_logits) {
        Ok(out) => out,
        Err(err) => {
            state.hist.truncate(pos);
            return Err(err);
        }
    };

    let accepted = tokens.len();
    let (new_c, new_pos) = (c + 1, pos + accepted);
    model.s.set_ctl_v(new_c, new_pos, (3 + accepted) as u32);

    // M2: Do NOT publish updated `state.c` / `state.pos` until fallible MTP refresh succeeds.
    let max_drafts = state.adapt.active_max();
    let (drafts, probs, next_seed) = if let Some(mt) = mtp {
        let allow_drafts = allow_next_drafts && model.lmh.is_some();
        let res = run_cb_mtp_refresh(
            model,
            mt,
            bufs,
            max_drafts,
            c,
            pos,
            new_c,
            new_pos,
            &tokens,
            vocab,
            allow_drafts,
            sink,
        );
        let (d, p) = match res {
            Ok(v) => v,
            Err(err) => {
                state.hist.truncate(pos);
                return Err(err);
            }
        };
        let seed = if allow_drafts {
            MtpSeedState::Ready
        } else {
            MtpSeedState::NeedsDraftOnly
        };
        (d, p, seed)
    } else {
        (Vec::new(), Vec::new(), state.mtp_seed)
    };
    state.hist.truncate(new_pos);
    state.c = new_c;
    state.pos = new_pos;
    state.mtp_seed = next_seed;
    if allow_next_drafts {
        state.observe_verify_round(w, accepted, drafts.len());
    } else {
        state.clear_cached_drafts();
    }
    Ok(SpecStepOutcome {
        emitted: tokens,
        drafts,
        probs,
    })
}

/// Standard `M = 1` two-CB decode step (`cb_a` + CPU `gather` + `cb_b`), draining BOTH CBs (B1).
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_standard_decode(
    model: &crate::run::Model,
    hist: &mut Vec<u32>,
    next_pos: &mut usize,
    last_token: u32,
    mode: StepMode,
    vocab: usize,
    max_context: usize,
    sink: &mut CbSink<'_>,
) -> Result<StepOutput> {
    let consume_pos = *next_pos;
    let out_pos = consume_pos + 1;
    super::guards::check_decode_context_fits(
        consume_pos,
        consume_pos,
        max_context,
        crate::eng::nslot(),
    )?;
    if model.layers[0].ple.is_some() {
        return Err(RuntimeError::Runtime(
            "MetalStepDevice cb_a / eng::gather overlap requires layer 0 without PLE".into(),
        ));
    }
    let greedy = mode == StepMode::Greedy;
    if !greedy {
        let _ = checked_f32_slice(&model.s.lg, vocab, "standard decode s.lg")?;
    }
    crate::run::put(&model.s.toks, consume_pos, &[last_token]);
    hist.push(last_token);
    let gpu_res = run_trunk_plan(
        model,
        model_trunk_plan(model),
        sink,
        |ea| model.enc_a(ea, consume_pos),
        || {
            crate::eng::gather(&model.ng, &model.s, hist, consume_pos);
        },
        |eb| model.enc_b(eb, consume_pos, greedy, !greedy),
    );
    if let Err(err) = gpu_res {
        hist.truncate(consume_pos);
        return Err(err);
    }
    let out = if greedy {
        let tok = read_u32_at(&model.s.toks, out_pos)?;
        crate::ple::validate_token(tok, vocab, "MetalStepDevice standard")
            .map_err(RuntimeError::Runtime)?;
        StepOutput::Tokens(vec![tok])
    } else {
        let lg = checked_f32_slice(&model.s.lg, vocab, "standard decode s.lg")?.to_vec();
        StepOutput::Logits(lg)
    };
    *next_pos = out_pos;
    Ok(out)
}

/// Serial `w = 1` fallback on an `Mtp2Only` session (Logits or context ceiling), keeping `ctl`
/// parity aligned with `k_gdn_step_m2` and marking MTP for lazy re-seeding.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_mtp2_serial(
    model: &crate::run::Model,
    bufs: &MetalSpecBuffers,
    state: &mut MxDcState,
    last_token: u32,
    mode: StepMode,
    vocab: usize,
    max_context: usize,
    sink: &mut CbSink<'_>,
) -> Result<StepOutput> {
    let (c_val, pos_val) = (state.c, state.pos);
    super::guards::check_decode_context_fits(c_val, pos_val, max_context, crate::eng::nslot())?;
    check_layer0_no_ple(model)?;
    let greedy = mode == StepMode::Greedy;
    if !greedy {
        let _ = checked_f32_slice(&model.s.lg, vocab, "Mtp2 serial s.lg")?;
    }
    crate::run::put(&model.s.toks, pos_val, &[last_token]);
    state.hist.push(last_token);
    let res = run_trunk_cbs(
        model,
        &state.hist,
        c_val,
        pos_val,
        1,
        false,
        sink,
        |eb, en| {
            if greedy {
                if let Some(l) = &model.lmh {
                    l.encode(eb, &model.s.mixed, 0, &bufs.sp, 0);
                } else {
                    en.logits(&model.s, &model.hd);
                    en.argmax(&model.s, pos_val + 1);
                }
            } else {
                en.logits(&model.s, &model.hd);
            }
        },
    );
    if let Err(err) = res {
        state.hist.truncate(pos_val);
        return Err(err);
    }
    let out = if greedy {
        let tok = if model.lmh.is_some() {
            read_u32_at(&bufs.sp, 0)?
        } else {
            read_u32_at(&model.s.toks, pos_val + 1)?
        };
        crate::ple::validate_token(tok, vocab, "MetalStepDevice Mtp2 serial")
            .map_err(RuntimeError::Runtime)?;
        StepOutput::Tokens(vec![tok])
    } else {
        StepOutput::Logits(checked_f32_slice(&model.s.lg, vocab, "Mtp2 serial s.lg")?.to_vec())
    };
    model.s.set_ctl(c_val + 1, pos_val + 1, true);
    (state.c, state.pos) = (c_val + 1, pos_val + 1);
    state.clear_cached_drafts();
    state.mtp_seed = MtpSeedState::NeedsLayerAndDraft;
    Ok(out)
}
