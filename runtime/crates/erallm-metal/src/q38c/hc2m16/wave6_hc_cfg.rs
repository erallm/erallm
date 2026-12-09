//! ADR-0003 Metal Wave 6C open checks (`ERALLM_METAL_WAVE6_HC_PF`): the toggle itself is parsed once, before
//! `METAL_OPEN_LOCK` and the quarantine reap, by `spec_runtime::preflight_wave6b_env` (`Wave6bEnvCfg::hc_pf`). This
//! module holds the STQ store preflight ([`w6c_preflight_stq`]), the model / env prerequisites checked before load
//! ([`w6c_open_check`]), the scratch layout and its capacity / 32-bit index bounds (all `u128` checked), the
//! loaded-model gate run before `promote_ready` ([`w6c_open_gate`]) and its MTP-layer half ([`w6c_mtp_gate`]).
use super::wave6_hc::{validate_shape, KERNELS, MTILE};
use crate::backend::spec_runtime::ENV_WAVE6_HC_PF;

/// Env names read by the prerequisite checks (same exact-string parse as their readers).
const ENV_FUSE: &str = "Q38_FUSE";
const ENV_MEGA: &str = "Q38_MEGA";
const ENV_GDN: &str = "Q38_GDN";
const ENV_HC2: &str = "Q38_HC2";
const ENV_HC2MMA: &str = "Q38_HC2MMA";
const ENV_PREFILL_PF: &str = "Q38_PREFILL_PF";
/// Smallest logical `M` the M2 `*_pf` prefill dispatches (`pf_dispatch_eligible`: `M > 6`).
const PF_MIN_ROWS: usize = 7;

/// `a * b` / `a + b` in `u128`, `None` on overflow (every layout / bound product goes through these).
fn mul(a: u128, b: u128) -> Option<u128> {
    a.checked_mul(b)
}
fn add(a: u128, b: u128) -> Option<u128> {
    a.checked_add(b)
}

/// `[xg_down_off, xg_up_off, n_bytes, part_bytes, blk_bytes]` for `m` rows (`None` on `u128` overflow).
fn layout128(d: usize, low: usize, m: u128) -> Option<[u128; 5]> {
    let (fh, low) = (mul(4, d as u128)?, low as u128);
    let al = |v: u128| add(v, 255).map(|v| v / 256 * 256);
    let xd = al(mul(mul(2, m)?, fh)?)?;
    let xu = al(mul(mul(2, m)?, low)?)?;
    let n = add(xd, mul(mul(4, m)?, fh / 64)?)?;
    let part = add(xu, mul(mul(8, m)?, low / 64)?)?;
    Some([xd, xu, n, part, mul(64, m)?])
}

/// Byte layout of the Wave 6C scratch for `m` rows inside the reused `Scr` buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HcPfLayout {
    /// `xg_down` byte offset in `Scr::n` (256 B aligned after the `m * FH` FP16 `n_h16`).
    pub xg_down_off: u64,
    /// `xg_up` byte offset in `Scr::part` (256 B aligned after the `m * FLOW` FP16 `m_h16`).
    pub xg_up_off: u64,
    /// Bytes needed in `Scr::n`, `Scr::part`, `Scr::blk`.
    pub n_bytes: u64,
    pub part_bytes: u64,
    pub blk_bytes: u64,
}

impl HcPfLayout {
    /// `Err` when any offset / byte count overflows `u128` or does not fit `u64`.
    pub fn try_new(d: usize, low: usize, m: usize) -> Result<HcPfLayout, String> {
        let v = layout128(d, low, m as u128)
            .and_then(|a| {
                a.map(|x| u64::try_from(x).ok())
                    .into_iter()
                    .collect::<Option<Vec<u64>>>()
            })
            .ok_or_else(|| {
                format!(
                    "{ENV_WAVE6_HC_PF}=1: scratch layout overflows at {m} rows (d={d}, low={low})"
                )
            })?;
        Ok(HcPfLayout {
            xg_down_off: v[0],
            xg_up_off: v[1],
            n_bytes: v[2],
            part_bytes: v[3],
            blk_bytes: v[4],
        })
    }
    /// [`HcPfLayout::try_new`] for bounds-checked rows (dispatch after [`check_capacity`]); panics otherwise.
    pub fn new(d: usize, low: usize, m: usize) -> HcPfLayout {
        Self::try_new(d, low, m).unwrap_or_else(|e| panic!("{e}"))
    }
    /// `xg_down` offset in floats (the `cfg.z` of `k_hc_w6_wr_norm`).
    pub fn xg_down_off_f32(&self) -> u32 {
        (self.xg_down_off / 4) as u32
    }
}

/// Every 32-bit (`uint`) element index of the 3 kernels at `rows` rows fits `u32`, every pre-clamp tile row
/// (`c0 + MTILE - 1`) fits `u32`, and every byte count fits `usize`: scratch `h` / `n_h16`, `mixed`, `blkp`, `inj`,
/// `xg_down`, `m_h16`, `xg_up` (and the `n` / `part` byte ends), the down / up `Wp` (`FH * FLOW / 8` `uint2`) and
/// `Wsb` (`FLOW * FH / 64`, `FH * FLOW / 64`) weights, and `w.norm` / `w.inj` (`4 * FH`). Because Wave 6E-3 clamps
/// tail-tile device reads to `M_tot - 1`, buffer bounds use actual `rows` while `r_pad` guards `c0 + 63` before clamp.
pub fn index_bounds(d: usize, low: usize, rows: usize) -> Result<(), String> {
    let at = format!("at {rows} rows (d={d}, low={low})");
    let ov = |what: &str| format!("{ENV_WAVE6_HC_PF}=1: `{what}` size overflows {at}");
    let (dd, lw, mt) = (d as u128, low as u128, MTILE as u128);
    let fh = mul(4, dd).ok_or_else(|| ov("FH"))?;
    let r = rows as u128;
    let r_pad = mul(r.div_ceil(mt), mt);
    let [xd, xu, n_b, part_b, blk_b] = layout128(d, low, r).ok_or_else(|| ov("scratch layout"))?;
    let idx: [(&str, Option<u128>); 13] = [
        ("pre-clamp tile row", r_pad),
        ("h / n_h16", mul(r, fh)),
        ("mixed", mul(r, dd)),
        ("blkp", mul(r, 16)),
        ("inj", mul(r, 4)),
        ("xg_down", mul(r, fh / 64).and_then(|v| add(xd / 4, v))),
        ("m_h16", mul(r, lw)),
        ("xg_up", mul(r, lw / 32).and_then(|v| add(xu / 4, v))),
        ("n bytes", Some(n_b)),
        ("part bytes", Some(part_b)),
        ("Wp (down / up uint2)", mul(fh, lw).map(|v| v / 8)),
        (
            "Wsb",
            mul(lw, fh / 64)
                .zip(mul(fh, lw / 64))
                .map(|(a, b)| a.max(b)),
        ),
        ("w.norm / w.inj", mul(4, fh)),
    ];
    for (what, v) in idx {
        match v {
            None => return Err(ov(what)),
            Some(v) if v > u32::MAX as u128 => {
                return Err(format!(
                    "{ENV_WAVE6_HC_PF}=1: 32-bit MSL index `{what}` {v} > u32::MAX {at}"
                ))
            }
            Some(_) => {}
        }
    }
    let bytes: [(&str, Option<u128>); 7] = [
        ("Wp bytes", mul(fh, lw)),
        ("h bytes", mul(r, fh).and_then(|v| mul(v, 4))),
        ("n bytes", Some(n_b)),
        ("part bytes", Some(part_b)),
        ("blk bytes", Some(blk_b)),
        ("mixed bytes", mul(r, dd).and_then(|v| mul(v, 4))),
        ("inj bytes", mul(16, r)),
    ];
    match bytes
        .iter()
        .find(|(_, v)| v.is_none_or(|v| v > usize::MAX as u128))
    {
        Some((what, _)) => Err(format!("{ENV_WAVE6_HC_PF}=1: `{what}` > usize::MAX {at}")),
        None => Ok(()),
    }
}

/// Byte lengths of the scratch buffers the 3 kernels touch (`br` is the STQ branch output of the fused write).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HcPfScrBytes {
    pub h: u64,
    pub n: u64,
    pub part: u64,
    pub blk: u64,
    pub mixed: u64,
    pub inj: u64,
    pub br: u64,
}

/// `Err` naming the first scratch buffer too small for `m` Wave 6C rows (layout of [`HcPfLayout::new`]).
pub fn check_capacity(d: usize, low: usize, m: usize, b: &HcPfScrBytes) -> Result<(), String> {
    index_bounds(d, low, m)?;
    let l = HcPfLayout::try_new(d, low, m)?;
    // In range after `index_bounds` (`m * 4 d <= u32::MAX`); `u128` keeps the products overflow-free regardless.
    let (fd, mm) = (d as u128, m as u128);
    let need = [
        ("h", b.h, 16 * mm * fd),
        ("n (n_h16 + 256 B aligned xg_down)", b.n, l.n_bytes as u128),
        (
            "part (m_h16 + 256 B aligned xg_up)",
            b.part,
            l.part_bytes as u128,
        ),
        ("blk (blkp)", b.blk, l.blk_bytes as u128),
        ("mixed", b.mixed, 4 * mm * fd),
        ("inj", b.inj, 16 * mm),
        ("stq_br", b.br, 4 * mm * fd),
    ];
    for (name, have, want) in need {
        if (have as u128) < want {
            return Err(format!(
                "{ENV_WAVE6_HC_PF}=1: scratch `{name}` holds {have} B < {want} B needed for {m} rows"
            ));
        }
    }
    Ok(())
}

/// Largest chunk `wave2::plan_chunks_tail` can ever emit for `(chunk_m, tail_merge_max, cap)`: it merges only a
/// strict tail `tail < chunk_m` (`tail <= min(tail_merge_max, chunk_m - 1)`), bounded by `cap`.
pub fn w6c_max_chunk_rows(chunk_m: usize, tail_merge_max: usize, cap: usize) -> usize {
    let max_tail = tail_merge_max.min(chunk_m.saturating_sub(1));
    chunk_m.saturating_add(max_tail).min(cap).max(chunk_m)
}

/// Pre-load Wave 6C prerequisites returning the validated `Q38_BMAX` scratch floor (`Some(mscr)` when `hc_pf` is on,
/// `None` when off). Reuses `pre_bmax` if Wave 6A already validated `Q38_BMAX` in the same open.
pub fn open_check_bmax_at(
    hc_pf: bool,
    (d, low, hc): (usize, usize, usize),
    (chunk_m, tail_merge_max): (usize, usize),
    get: impl Fn(&str) -> Result<String, std::env::VarError>,
    latched_pf: Option<bool>,
    pre_bmax: Option<usize>,
) -> Result<Option<usize>, String> {
    if !hc_pf {
        return Ok(None);
    }
    let e = |why: String| Err(format!("{ENV_WAVE6_HC_PF}=1 {why}"));
    if let Err(why) = validate_shape(d, low, hc) {
        return e(format!("unsupported model shape: {why}"));
    }
    let alloc_m = crate::wave2::prefill_alloc_rows_for(chunk_m, tail_merge_max, true);
    let max_m = w6c_max_chunk_rows(chunk_m, tail_merge_max, alloc_m);
    if max_m < PF_MIN_ROWS {
        return e(format!(
            "needs batched M2 prefill chunks of > 6 rows (chunk={chunk_m} + tail_merge_max={tail_merge_max} reaches at most {max_m} rows and never dispatches the HC prefill path)"
        ));
    }
    let raw_bmax = match pre_bmax {
        Some(b) => b,
        None => crate::wave2::parse_bmax(get(crate::wave2::ENV_BMAX))
            .map_err(|why| format!("{ENV_WAVE6_HC_PF}=1 {why}"))?,
    };
    let mscr = crate::eng::MMAX.max(raw_bmax);
    index_bounds(d, low, crate::wave2::w6_moe_alloc_rows(alloc_m, mscr))?;
    let off = |k: &str| get(k).as_deref() == Ok("0");
    if off(ENV_FUSE) {
        return e(format!("requires fused kernels: {ENV_FUSE}=0"));
    }
    if get(ENV_MEGA).is_ok_and(|v| v != "0") {
        return e(format!("conflicts with the {ENV_MEGA} megakernel"));
    }
    let gdn = get(ENV_GDN);
    if gdn.as_deref().is_ok_and(|v| v != "f32r4" && v != "f32r8") {
        return e(format!(
            "needs batched prefill with FP32 GDN state: {ENV_GDN}={gdn:?}"
        ));
    }
    if off(ENV_HC2) || off(ENV_HC2MMA) {
        return e(format!(
            "requires the a8 MMA8 HC weights: {ENV_HC2}=0 / {ENV_HC2MMA}=0 disables them"
        ));
    }
    match latched_pf {
        Some(false) => e(format!(
            "requires the M2 `*_pf` prefill: this process already latched {ENV_PREFILL_PF}=0; restart it"
        )),
        None if off(ENV_PREFILL_PF) => e(format!(
            "requires the M2 `*_pf` prefill: {ENV_PREFILL_PF}=0 would silently run the legacy HC path"
        )),
        _ => Ok(Some(raw_bmax)),
    }
}

/// Convenience wrapper over [`open_check_bmax_at`] when the caller does not propagate `bmax`.
pub fn open_check_at(
    hc_pf: bool,
    shape: (usize, usize, usize),
    rows: (usize, usize),
    get: impl Fn(&str) -> Result<String, std::env::VarError>,
    latched_pf: Option<bool>,
) -> Result<(), String> {
    open_check_bmax_at(hc_pf, shape, rows, get, latched_pf, None).map(|_| ())
}

/// Checked full `Scr::part` allocation (`4 * m_cap * max(mix_out_nsl_max * d, 16 * low) <= usize::MAX`) in `u128`.
fn check_part_alloc_u128(cfg: &crate::model_cfg::ModelCfg, m_cap: usize) -> Result<(), String> {
    let ov =
        || format!("{ENV_WAVE6_HC_PF}=1: `s.part` full allocation overflows usize at {m_cap} rows");
    let gvd = mul(cfg.gdn_vh as u128, cfg.gdn_vd_head as u128).ok_or_else(ov)?;
    let qout = mul(cfg.qsa_qh as u128, cfg.qsa_hd as u128).ok_or_else(ov)?;
    let nsl = (gvd / 1024).max(qout / 1024);
    let mix_part = mul(nsl, cfg.d as u128).ok_or_else(ov)?;
    let hc_part = mul(16, cfg.hc_lr as u128).ok_or_else(ov)?;
    let bytes = mul(4, mul(m_cap as u128, mix_part.max(hc_part)).ok_or_else(ov)?).ok_or_else(ov)?;
    if bytes > usize::MAX as u128 {
        return Err(ov());
    }
    Ok(())
}

/// [`open_check_bmax_at`] on a `ModelCfg` + full `s.part` allocation check, as `RuntimeError::Config`.
pub(crate) fn open_check_cfg_bmax(
    hc_pf: bool,
    cfg: &crate::model_cfg::ModelCfg,
    rows: (usize, usize),
    get: impl Fn(&str) -> Result<String, std::env::VarError>,
    latched_pf: Option<bool>,
    pre_bmax: Option<usize>,
) -> erallm_runtime::Result<Option<usize>> {
    let raw = open_check_bmax_at(
        hc_pf,
        (cfg.d, cfg.hc_lr, cfg.hc),
        rows,
        get,
        latched_pf,
        pre_bmax,
    )
    .map_err(erallm_runtime::RuntimeError::Config)?;
    if let Some(b) = raw {
        let alloc_m = crate::wave2::prefill_alloc_rows_for(rows.0, rows.1, true);
        let m_cap = crate::wave2::w6_moe_alloc_rows(alloc_m, crate::eng::MMAX.max(b));
        check_part_alloc_u128(cfg, m_cap).map_err(erallm_runtime::RuntimeError::Config)?;
    }
    Ok(raw)
}

/// [`open_check_cfg_bmax`] without `pre_bmax` (test wrapper).
#[cfg(test)]
pub(crate) fn open_check_cfg(
    hc_pf: bool,
    cfg: &crate::model_cfg::ModelCfg,
    rows: (usize, usize),
    get: impl Fn(&str) -> Result<String, std::env::VarError>,
    latched_pf: Option<bool>,
) -> erallm_runtime::Result<()> {
    open_check_cfg_bmax(hc_pf, cfg, rows, get, latched_pf, None).map(|_| ())
}

/// Live [`open_check_cfg_bmax`] for the Metal open (inside `METAL_OPEN_LOCK`, before any q38c global is mutated).
pub(crate) fn w6c_open_check(
    hc_pf: bool,
    cfg: &crate::model_cfg::ModelCfg,
    rows: (usize, usize),
    pre_bmax: Option<usize>,
) -> erallm_runtime::Result<Option<usize>> {
    open_check_cfg_bmax(
        hc_pf,
        cfg,
        rows,
        |k| std::env::var(k),
        crate::prefill::prefill_pf_latched(),
        pre_bmax,
    )
}

/// Astra R1 M3: Wave 6C on a non-STQ checkpoint (no `.trellis` tensors) is `Err` from store metadata, before the
/// process profile is inspected or the load runs (`spec_exec::w6_preflight_store`).
pub fn w6c_preflight_stq(hc_pf: bool, is_stq: bool) -> Result<(), String> {
    if hc_pf && !is_stq {
        return Err(format!(
            "{ENV_WAVE6_HC_PF}=1 requires an STQ (trellis-w15) checkpoint; no `.trellis` tensors"
        ));
    }
    Ok(())
}

/// Loaded-model facts the open gate judges (pure, see [`w6c_open_gate`]).
#[derive(Clone, Debug, Default)]
pub struct HcPfLoaded<'a> {
    pub hc_pf: bool,
    pub batch_unmet: Option<&'a str>,
    pub fuse: bool,
    pub hc2: bool,
    pub hc2mma: bool,
    pub pf_on: bool,
    pub all_hc_a8: bool,
    pub missing_kernel: Option<&'static str>,
    pub rows: usize,
    pub scr: HcPfScrBytes,
}

/// Loaded-model half of the open check (before `promote_ready`; a reject rolls back like every check there).
pub fn loaded_gate(d: usize, low: usize, f: &HcPfLoaded<'_>) -> Result<(), String> {
    if !f.hc_pf {
        return Ok(());
    }
    let e = |why: String| Err(format!("{ENV_WAVE6_HC_PF}=1 {why}"));
    if let Some(why) = f.batch_unmet {
        return e(format!(
            "conflicts with {why}: batched prompt prefill would be disabled"
        ));
    }
    if !(f.fuse && f.hc2 && f.hc2mma && f.pf_on) {
        return e(format!(
            "requires fused HC2 MMA kernels and the M2 `*_pf` prefill (fuse={}, hc2={}, hc2mma={}, prefill_pf={})",
            f.fuse, f.hc2, f.hc2mma, f.pf_on
        ));
    }
    if !f.all_hc_a8 {
        return e("requires every layer's HC weights in the a8 MMA8 layout (`w.cm`)".into());
    }
    if let Some(k) = f.missing_kernel {
        return e(format!("pipeline `{k}` was not compiled"));
    }
    check_capacity(d, low, f.rows, &f.scr)
}

/// [`loaded_gate`] on a loaded model (`batch_unmet`: `spec_exec::batch_prefill_unmet` at the session chunk).
pub(crate) fn w6c_open_gate(
    model: &crate::run::Model,
    batch_unmet: Option<&str>,
) -> Result<(), String> {
    if !model.s.w6c_hc_pf {
        return Ok(());
    }
    let cfg = crate::model_cfg::global_cfg();
    let f = HcPfLoaded {
        hc_pf: model.s.w6c_hc_pf,
        batch_unmet,
        fuse: model.k.fuse,
        hc2: model.k.hc2,
        hc2mma: crate::eng::hc2mma_on(),
        pf_on: crate::prefill::prefill_pf_on(),
        all_hc_a8: model.layers.iter().all(|l| l.ha.cm && l.hm.cm),
        missing_kernel: KERNELS.iter().copied().find(|n| !model.k.has_pipeline(n)),
        rows: model.s.prefill_rows.max(crate::prefill::prefill_m()),
        scr: model.s.w6c_scr_bytes(),
    };
    loaded_gate(cfg.d, cfg.hc_lr, &f)
}

/// MTP-layer facts the Wave 6C open gate judges (the MTP layer prefill runs `prefill_layer` -> the Wave 6C HC).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HcPfMtp {
    /// `layer.ha.cm` / `layer.hm.cm` (a8 MMA8 chunk-major HC weights).
    pub ha_a8: bool,
    pub hm_a8: bool,
    /// `Mtp::encode_prefill` batches the layer (STQ attention + STQ pe + 16-bit router); else per-token `M = 1`.
    pub stq_batch: bool,
}

/// Astra R1 M2: the MTP layer the session keeps must run the Wave 6C HC prefill (a8 HC weights, batched STQ
/// prefill); otherwise `mc > 6` MTP prefill panics in dispatch or silently falls back per token. `Ok` without MTP.
pub fn mtp_gate(hc_pf: bool, mtp: Option<HcPfMtp>) -> Result<(), String> {
    let Some(m) = mtp.filter(|_| hc_pf) else {
        return Ok(());
    };
    if !(m.ha_a8 && m.hm_a8) {
        return Err(format!(
            "{ENV_WAVE6_HC_PF}=1 requires the MTP layer's HC weights in the a8 MMA8 layout (ha.cm={}, hm.cm={})",
            m.ha_a8, m.hm_a8
        ));
    }
    if !m.stq_batch {
        return Err(format!(
            "{ENV_WAVE6_HC_PF}=1 requires batched STQ prefill of the MTP layer (STQ attention / pe, 16-bit router)"
        ));
    }
    Ok(())
}

/// Live [`mtp_gate`] on the MTP the session keeps (before `promote_ready`; a reject rolls back).
pub(crate) fn w6c_mtp_gate(
    hc_pf: bool,
    mtp: Option<&crate::mtp::Mtp>,
) -> erallm_runtime::Result<()> {
    let facts = mtp.map(|m| {
        let l = &m.layer;
        HcPfMtp {
            ha_a8: l.ha.cm,
            hm_a8: l.hm.cm,
            stq_batch: l.stq_attn.is_some()
                && l.stq_pe.is_some()
                && l.rtr.as_ref().is_some_and(|r| r.bits == 16),
        }
    });
    mtp_gate(hc_pf, facts).map_err(erallm_runtime::RuntimeError::Config)
}
