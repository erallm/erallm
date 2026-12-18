//! macOS `StorageModeShared` buffer capture & restore I/O for [`super::prefix::MetalPrefixSnapshot`].

use erallm_runtime::engine::{
    DeviceHealthState, HybridPrefixCache, SpecController, StampedPrefixSnapshot,
};
use erallm_runtime::{Result, RuntimeError};
use metal::Buffer;

use super::prefix::{
    MetalLayerSnapshot, MetalMtpSnapshot, MetalPrefixSnapshot, MetalSnapshotFingerprint,
};

fn copy_from_buf(buf: &Buffer, byte_off: usize, len: usize, label: &str) -> Result<Vec<u8>> {
    let cap = buf.length() as usize;
    let end = byte_off.checked_add(len).ok_or_else(|| {
        RuntimeError::Runtime(format!(
            "{label}: byte offset overflow ({byte_off} + {len})"
        ))
    })?;
    if end > cap {
        return Err(RuntimeError::Runtime(format!(
            "{label}: read [{byte_off}..{end}) exceeds Metal buffer length {cap}"
        )));
    }
    let mut out = vec![0u8; len];
    if len > 0 {
        // SAFETY: `[byte_off..end) <= buf.length()` verified above; GPU command buffers idle.
        unsafe {
            std::ptr::copy_nonoverlapping(
                (buf.contents() as *const u8).add(byte_off),
                out.as_mut_ptr(),
                len,
            );
        }
    }
    Ok(out)
}

fn copy_to_buf(buf: &Buffer, byte_off: usize, src: &[u8], label: &str) -> Result<()> {
    let cap = buf.length() as usize;
    let end = byte_off.checked_add(src.len()).ok_or_else(|| {
        RuntimeError::Runtime(format!(
            "{label}: byte offset overflow ({byte_off} + {})",
            src.len()
        ))
    })?;
    if end > cap {
        return Err(RuntimeError::Runtime(format!(
            "{label}: write [{byte_off}..{end}) exceeds Metal buffer length {cap}"
        )));
    }
    if !src.is_empty() {
        // SAFETY: `[byte_off..end) <= buf.length()` verified above; GPU command buffers idle.
        unsafe {
            std::ptr::copy_nonoverlapping(
                src.as_ptr(),
                (buf.contents() as *mut u8).add(byte_off),
                src.len(),
            );
        }
    }
    Ok(())
}

fn zero_buf(buf: &Buffer) {
    let cap = buf.length() as usize;
    if cap > 0 {
        // SAFETY: `cap == buf.length()` and GPU is idle under `&mut self`.
        unsafe {
            std::ptr::write_bytes(buf.contents() as *mut u8, 0, cap);
        }
    }
}

fn capture_kv_packed(
    buf: &Buffer,
    kvh: usize,
    tmax: usize,
    len: usize,
    row_b: usize,
    label: &str,
) -> Result<Vec<u8>> {
    let head_stride = tmax
        .checked_mul(row_b)
        .ok_or_else(|| RuntimeError::Runtime(format!("{label}: head stride overflow")))?;
    let chunk_b = len
        .checked_mul(row_b)
        .ok_or_else(|| RuntimeError::Runtime(format!("{label}: chunk size overflow")))?;
    let total = kvh
        .checked_mul(chunk_b)
        .ok_or_else(|| RuntimeError::Runtime(format!("{label}: total size overflow")))?;
    let cap = buf.length() as usize;
    let mut out = vec![0u8; total];
    for kh in 0..kvh {
        let src_off = kh
            .checked_mul(head_stride)
            .ok_or_else(|| RuntimeError::Runtime(format!("{label}: head {kh} offset overflow")))?;
        let src_end = src_off
            .checked_add(chunk_b)
            .ok_or_else(|| RuntimeError::Runtime(format!("{label}: head {kh} end overflow")))?;
        let dst_off = kh
            .checked_mul(chunk_b)
            .ok_or_else(|| RuntimeError::Runtime(format!("{label}: head {kh} dst overflow")))?;
        if src_end > cap {
            return Err(RuntimeError::Runtime(format!(
                "{label}: head {kh} read [{src_off}..{src_end}) exceeds Metal buffer {cap}"
            )));
        }
        if chunk_b > 0 {
            // SAFETY: `src_end <= buf.length()` and `dst_off + chunk_b <= out.len()` verified above.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    (buf.contents() as *const u8).add(src_off),
                    out.as_mut_ptr().add(dst_off),
                    chunk_b,
                );
            }
        }
    }
    Ok(out)
}

fn restore_kv_packed(
    buf: &Buffer,
    src: &[u8],
    kvh: usize,
    tmax: usize,
    len: usize,
    row_b: usize,
    label: &str,
) -> Result<()> {
    let head_stride = tmax
        .checked_mul(row_b)
        .ok_or_else(|| RuntimeError::Runtime(format!("{label}: head stride overflow")))?;
    let chunk_b = len
        .checked_mul(row_b)
        .ok_or_else(|| RuntimeError::Runtime(format!("{label}: chunk size overflow")))?;
    let expected = kvh
        .checked_mul(chunk_b)
        .ok_or_else(|| RuntimeError::Runtime(format!("{label}: total size overflow")))?;
    if src.len() != expected {
        return Err(RuntimeError::Runtime(format!(
            "{label}: packed KV len {} != {expected}",
            src.len()
        )));
    }
    let cap = buf.length() as usize;
    for kh in 0..kvh {
        let dst_off = kh
            .checked_mul(head_stride)
            .ok_or_else(|| RuntimeError::Runtime(format!("{label}: head {kh} offset overflow")))?;
        let dst_end = dst_off
            .checked_add(chunk_b)
            .ok_or_else(|| RuntimeError::Runtime(format!("{label}: head {kh} end overflow")))?;
        let src_off = kh
            .checked_mul(chunk_b)
            .ok_or_else(|| RuntimeError::Runtime(format!("{label}: head {kh} src overflow")))?;
        if dst_end > cap {
            return Err(RuntimeError::Runtime(format!(
                "{label}: head {kh} write [{dst_off}..{dst_end}) exceeds Metal buffer {cap}"
            )));
        }
        if chunk_b > 0 {
            // SAFETY: `dst_end <= buf.length()` and `src_off + chunk_b <= src.len()` verified above.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src.as_ptr().add(src_off),
                    (buf.contents() as *mut u8).add(dst_off),
                    chunk_b,
                );
            }
        }
    }
    Ok(())
}

/// Build the architectural and KV/GDN runtime fingerprint for a loaded Metal model.
pub(crate) fn build_fingerprint(
    model: &crate::run::Model,
    has_mtp: bool,
) -> MetalSnapshotFingerprint {
    let cfg = crate::model_cfg::global_cfg();
    MetalSnapshotFingerprint {
        nl: model.layers.len(),
        d: cfg.d,
        h: cfg.h(),
        gdn_vh: cfg.gdn_vh,
        gdn_kd: cfg.gdn_kd,
        gdn_vd_head: cfg.gdn_vd_head,
        gdn_ch: cfg.gdn_ch(),
        qsa_kvh: cfg.qsa_kvh,
        qsa_hd: cfg.qsa_hd,
        kv_row_bytes: crate::eng::kv_row_bytes(),
        kv_q: crate::eng::kv_q(),
        kv16: crate::eng::kv16(),
        kvb_mtp: crate::eng::kvb_mtp(),
        qsa_on: crate::qsa::qsa_on(),
        idx_hd: cfg.idx_hd,
        idx_cr: cfg.idx_cr,
        gdn_mode: model.k.gdn.clone(),
        has_mtp,
        layer_is_gdn: model
            .layers
            .iter()
            .map(|ly| matches!(ly.mix, crate::eng::Mix::Gdn { .. }))
            .collect(),
        layer_has_ple: model.layers.iter().map(|ly| ly.ple.is_some()).collect(),
    }
}

fn capture_mtp_layer(
    mt: &crate::mtp::Mtp,
    fp: &MetalSnapshotFingerprint,
    tmax: usize,
    kv_len: usize,
) -> Result<(MetalMtpSnapshot, usize)> {
    let crate::eng::Mix::Attn {
        kc, vc, ik, ixr, ..
    } = &mt.layer.mix
    else {
        return Err(RuntimeError::Runtime(
            "MTP layer expected Mix::Attn during prefix capture".into(),
        ));
    };
    let row_b = fp
        .mtp_kv_row_bytes()
        .ok_or_else(|| RuntimeError::Runtime("MTP KV row bytes overflow".into()))?;
    let kc_b = capture_kv_packed(kc, fp.qsa_kvh, tmax, kv_len, row_b, "mtp.kc")?;
    let vc_b = capture_kv_packed(vc, fp.qsa_kvh, tmax, kv_len, row_b, "mtp.vc")?;
    let ik_b = copy_from_buf(ik, 0, fp.ik_bytes_for_len(kv_len), "mtp.ik")?;
    let ixr_b = copy_from_buf(ixr, 0, fp.ixr_bytes(), "mtp.ixr")?;
    let nbytes = kc_b.len() + vc_b.len() + ik_b.len() + ixr_b.len();
    Ok((
        MetalMtpSnapshot {
            kv_len,
            kc: kc_b,
            vc: vc_b,
            ik: ik_b,
            ixr: ixr_b,
        },
        nbytes,
    ))
}

/// Capture a prefix-pure host-RAM snapshot at clean prefix end `L = prefix_len` (`mt` at `L - 1`).
///
/// Checks exact estimated payload size against `max_budget_bytes` BEFORE allocating any `Vec`
/// or copying from Metal buffers (M5); returns `Ok(None)` with zero allocations when over budget.
pub(crate) fn capture_snapshot(
    engine_id: u64,
    fp: &MetalSnapshotFingerprint,
    model: &crate::run::Model,
    mtp: Option<&crate::mtp::Mtp>,
    prefix_len: usize,
    greedy_tok0: Option<u32>,
    max_budget_bytes: usize,
) -> Result<Option<StampedPrefixSnapshot<MetalPrefixSnapshot>>> {
    let tmax = crate::eng::tmax();
    if engine_id == 0 || prefix_len == 0 || prefix_len > tmax {
        return Err(RuntimeError::Runtime(format!(
            "invalid prefix capture args (engine_id={engine_id}, prefix_len={prefix_len}, tmax={tmax})"
        )));
    }
    let estimated = fp.estimate_snapshot_bytes(prefix_len)?;
    if estimated > max_budget_bytes {
        return Ok(None);
    }
    let active_cs = 2 * ((prefix_len - 1) % 2) + 1;
    let mut layers = Vec::with_capacity(model.layers.len());
    let mut bytes = 0usize;

    for ly in &model.layers {
        match &ly.mix {
            crate::eng::Mix::Gdn { sf, cs, .. } => {
                let sf_b = copy_from_buf(sf, 0, fp.gdn_state_bytes(), "gdn.sf")?;
                let cv_b = copy_from_buf(&cs[active_cs], 0, fp.gdn_conv_bytes(), "gdn.cs")?;
                bytes += sf_b.len() + cv_b.len();
                layers.push(MetalLayerSnapshot::Gdn {
                    sf: sf_b,
                    conv: cv_b,
                });
            }
            crate::eng::Mix::Attn {
                kc, vc, ik, ixr, ..
            } => {
                let kc_b = capture_kv_packed(
                    kc,
                    fp.qsa_kvh,
                    tmax,
                    prefix_len,
                    fp.kv_row_bytes,
                    "attn.kc",
                )?;
                let vc_b = capture_kv_packed(
                    vc,
                    fp.qsa_kvh,
                    tmax,
                    prefix_len,
                    fp.kv_row_bytes,
                    "attn.vc",
                )?;
                let ik_b = copy_from_buf(ik, 0, fp.ik_bytes_for_len(prefix_len), "attn.ik")?;
                let ixr_b = copy_from_buf(ixr, 0, fp.ixr_bytes(), "attn.ixr")?;
                bytes += kc_b.len() + vc_b.len() + ik_b.len() + ixr_b.len();
                layers.push(MetalLayerSnapshot::Attn {
                    kc: kc_b,
                    vc: vc_b,
                    ik: ik_b,
                    ixr: ixr_b,
                });
            }
        }
    }

    let ring = copy_from_buf(&model.s.ring, 0, fp.ring_bytes(), "s.ring")?;
    let h0 = copy_from_buf(&model.s.h, 0, fp.h0_bytes(), "s.h[0]")?;
    bytes += ring.len() + h0.len();

    let mtp_snap = match mtp {
        Some(mt) => {
            let (ms, nb) = capture_mtp_layer(mt, fp, tmax, prefix_len - 1)?;
            bytes += nb;
            Some(ms)
        }
        None => None,
    };

    Ok(Some(StampedPrefixSnapshot::new(
        engine_id,
        prefix_len,
        bytes,
        greedy_tok0,
        MetalPrefixSnapshot {
            fingerprint: fp.clone(),
            layers,
            ring,
            h0,
            mtp: mtp_snap,
        },
    )))
}

fn restore_mtp_layer(
    mt: &crate::mtp::Mtp,
    saved: &MetalMtpSnapshot,
    fp: &MetalSnapshotFingerprint,
    tmax: usize,
) -> Result<()> {
    let crate::eng::Mix::Attn {
        kc, vc, ik, ixr, ..
    } = &mt.layer.mix
    else {
        return Err(RuntimeError::Runtime(
            "MTP layer expected Mix::Attn during prefix restore".into(),
        ));
    };
    let row_b = fp
        .mtp_kv_row_bytes()
        .ok_or_else(|| RuntimeError::Runtime("MTP KV row bytes overflow".into()))?;
    restore_kv_packed(
        kc,
        &saved.kc,
        fp.qsa_kvh,
        tmax,
        saved.kv_len,
        row_b,
        "restore mtp.kc",
    )?;
    restore_kv_packed(
        vc,
        &saved.vc,
        fp.qsa_kvh,
        tmax,
        saved.kv_len,
        row_b,
        "restore mtp.vc",
    )?;
    if !saved.ik.is_empty() {
        copy_to_buf(ik, 0, &saved.ik, "restore mtp.ik")?;
    }
    if !saved.ixr.is_empty() {
        copy_to_buf(ixr, 0, &saved.ixr, "restore mtp.ixr")?;
    }
    Ok(())
}

/// Verify that a stamped prefix snapshot belongs to `expected_engine_id` (non-zero).
pub(crate) fn check_snapshot_origin(stamped_engine_id: u64, expected_engine_id: u64) -> Result<()> {
    if expected_engine_id == 0 || stamped_engine_id != expected_engine_id {
        return Err(RuntimeError::Runtime(format!(
            "Metal prefix snapshot origin mismatch (snap={stamped_engine_id}, engine={expected_engine_id})"
        )));
    }
    Ok(())
}

/// Restore a validated prefix snapshot into live `StorageModeShared` Metal buffers.
pub(crate) fn restore_snapshot(
    stamped: &StampedPrefixSnapshot<MetalPrefixSnapshot>,
    expected_engine_id: u64,
    expected_fp: &MetalSnapshotFingerprint,
    model: &crate::run::Model,
    mtp: Option<&crate::mtp::Mtp>,
) -> Result<()> {
    let tmax = crate::eng::tmax();
    check_snapshot_origin(stamped.origin_engine_id, expected_engine_id)?;
    let snap = &stamped.payload;
    let prefix_len = stamped.prefix_len;
    snap.validate_for_restore(prefix_len, expected_fp, tmax)?;
    let par = (prefix_len - 1) % 2;

    for (ly, saved) in model.layers.iter().zip(&snap.layers) {
        match (&ly.mix, saved) {
            (
                crate::eng::Mix::Gdn {
                    sc,
                    sc2,
                    sf,
                    cs,
                    fb,
                    ..
                },
                MetalLayerSnapshot::Gdn { sf: sf_b, conv },
            ) => {
                copy_to_buf(sf, 0, sf_b, "restore gdn.sf")?;
                copy_to_buf(sc, 0, sf_b, "restore gdn.sc")?;
                zero_buf(sc2);
                for b in fb {
                    zero_buf(b);
                }
                for b in cs {
                    zero_buf(b);
                }
                copy_to_buf(&cs[2 * par], 0, conv, "restore gdn.cs[2p]")?;
                copy_to_buf(&cs[2 * par + 1], 0, conv, "restore gdn.cs[2p+1]")?;
            }
            (
                crate::eng::Mix::Attn {
                    kc, vc, ik, ixr, ..
                },
                MetalLayerSnapshot::Attn {
                    kc: kc_b,
                    vc: vc_b,
                    ik: ik_b,
                    ixr: ixr_b,
                },
            ) => {
                restore_kv_packed(
                    kc,
                    kc_b,
                    expected_fp.qsa_kvh,
                    tmax,
                    prefix_len,
                    expected_fp.kv_row_bytes,
                    "restore attn.kc",
                )?;
                restore_kv_packed(
                    vc,
                    vc_b,
                    expected_fp.qsa_kvh,
                    tmax,
                    prefix_len,
                    expected_fp.kv_row_bytes,
                    "restore attn.vc",
                )?;
                if !ik_b.is_empty() {
                    copy_to_buf(ik, 0, ik_b, "restore attn.ik")?;
                }
                if !ixr_b.is_empty() {
                    copy_to_buf(ixr, 0, ixr_b, "restore attn.ixr")?;
                }
            }
            _ => {
                return Err(RuntimeError::Runtime(
                    "Metal prefix restore layer variant mismatch".into(),
                ));
            }
        }
    }

    copy_to_buf(&model.s.ring, 0, &snap.ring, "restore s.ring")?;
    copy_to_buf(&model.s.h, 0, &snap.h0, "restore s.h[0]")?;
    crate::eng::ctl_identity(&model.s);
    if let (Some(mt), Some(saved_mt)) = (mtp, &snap.mtp) {
        restore_mtp_layer(mt, saved_mt, expected_fp, tmax)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn collect_memory_stats(
    mtp_enabled: bool,
    allocated_prefill_m: usize,
    spec_mode: super::guards::MetalSpecMode,
    health: &DeviceHealthState,
    spec_rt: &SpecController,
    prefix_cache: &HybridPrefixCache<MetalPrefixSnapshot>,
    probit_stats: Option<&metal::BufferRef>,
) -> Result<erallm_runtime::MemoryStats> {
    let mut ru = std::mem::MaybeUninit::<libc::rusage>::zeroed();
    // SAFETY: `getrusage(RUSAGE_SELF, &mut ru)` writes into valid aligned stack storage.
    let rc = unsafe { libc::getrusage(libc::RUSAGE_SELF, ru.as_mut_ptr()) };
    let rss_gib = if rc == 0 {
        // SAFETY: `getrusage` returned 0, so `ru` is initialized; macOS reports `ru_maxrss` in bytes.
        let bytes = unsafe { ru.assume_init().ru_maxrss };
        (bytes as f64) / (1024.0 * 1024.0 * 1024.0)
    } else {
        0.0
    };
    let mut metadata = std::collections::BTreeMap::new();
    for (k, v) in [
        ("mtp", mtp_enabled.to_string()),
        ("prefill_m", allocated_prefill_m.to_string()),
        ("unified_memory", "true".into()),
        ("metal_spec_mode", format!("{spec_mode:?}")),
        (
            "metal_mx_dc",
            (spec_mode == super::guards::MetalSpecMode::MxDc).to_string(),
        ),
        ("metal_quarantined", health.is_quarantined().to_string()),
        (
            "metal_session_invalid",
            health.is_session_invalid().to_string(),
        ),
        (
            "metal_spec_sampling",
            spec_rt.spec_sampling_enabled().to_string(),
        ),
        ("metal_pld", spec_rt.env_cfg.enable_pld.to_string()),
        ("metal_spec_gate", spec_rt.env_cfg.enable_gate.to_string()),
        (
            "metal_prefix_cache_enabled",
            prefix_cache.is_active().to_string(),
        ),
        ("metal_prefix_cache_entries", prefix_cache.len().to_string()),
        (
            "metal_prefix_cache_bytes",
            prefix_cache.used_bytes().to_string(),
        ),
        (
            "metal_prefix_cache_hits",
            prefix_cache.total_hits().to_string(),
        ),
        (
            "metal_prefix_cache_hits_exact",
            prefix_cache.hits_exact().to_string(),
        ),
        (
            "metal_prefix_cache_hits_partial",
            prefix_cache.hits_partial().to_string(),
        ),
        (
            "metal_prefix_cache_misses",
            prefix_cache.misses().to_string(),
        ),
        ("metal_spec_steps", spec_rt.telemetry.spec_steps.to_string()),
        (
            "metal_spec_accepted_tokens",
            spec_rt.telemetry.spec_accepted_tokens.to_string(),
        ),
        (
            "metal_sampled_spec_steps",
            spec_rt.telemetry.sampled_spec_steps.to_string(),
        ),
        (
            "metal_sampled_spec_tokens",
            spec_rt.telemetry.sampled_spec_tokens.to_string(),
        ),
        (
            "metal_last_sampled_verify_width",
            spec_rt.telemetry.last_sampled_verify_width.to_string(),
        ),
        (
            "metal_serial_steps",
            spec_rt.telemetry.serial_steps.to_string(),
        ),
    ] {
        metadata.insert(k.into(), v);
    }
    if !health.is_quarantined() {
        if let (Some(pcfg), Some(buf)) = (&crate::model_cfg::global_cfg().probit, probit_stats) {
            crate::probit::read_stats_buf(buf).insert_metadata(pcfg, &mut metadata);
        }
    }
    Ok({
        let mut v = erallm_runtime::MemoryStats::default();
        v.vram_weights_gib = 0.0;
        v.vram_allocated_gib = 0.0;
        v.vram_peak_gib = rss_gib;
        v.host_ram_ple_embed_gib = 0.0;
        v.host_ram_peak_gib = rss_gib;
        v.rss_gib = rss_gib;
        v.metadata = metadata;
        v
    })
}

#[cfg(test)]
mod tests {
    use super::check_snapshot_origin;

    #[test]
    fn check_snapshot_origin_rejects_zero_and_foreign_engine_id() {
        assert!(check_snapshot_origin(42, 42).is_ok());
        let err_zero = check_snapshot_origin(0, 0).unwrap_err().to_string();
        assert!(err_zero.contains("origin mismatch"), "{err_zero}");
        let err_expected_zero = check_snapshot_origin(7, 0).unwrap_err().to_string();
        assert!(
            err_expected_zero.contains("origin mismatch"),
            "{err_expected_zero}"
        );
        let err_foreign = check_snapshot_origin(7, 8).unwrap_err().to_string();
        assert!(err_foreign.contains("snap=7, engine=8"), "{err_foreign}");
    }
}
