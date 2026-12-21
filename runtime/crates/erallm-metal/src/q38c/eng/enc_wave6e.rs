//! ADR-0003 Metal Wave 6E-1 host side (`ERALLM_METAL_WAVE6_QSA_MASKED=1`): opt-in scratch (`W6eScr`), pipeline
//! binding (`Kern::bind_wave6e`) and the masked QSA prefill encoders (Wave 6F-1: per-sub-batch mask build, then one
//! whole-chunk attention dispatch). With the toggle off nothing here allocates, compiles or dispatches and
//! `prefill_attn_pf` keeps its baseline kernels unchanged.

use super::*;
use crate::qsa::wave6e::{
    self as w6e, W6E_ATTN_KERNEL, W6E_BQ, W6E_KERNELS, W6E_MASK_KERNEL, W6E_MASK_ROWS, W6E_MAX_M,
};

/// Wave 6E-1 session state: the open-validated toggle plus its scratch (both buffers `Some` iff `on`).
#[derive(Default)]
pub struct W6eScr {
    pub on: bool,
    /// Allocated chunk-local mask rows (`alloc_m`, `1..=W6E_MAX_M` when `on`, `0` when off).
    pub mask_rows: usize,
    /// `qmask[mask_rows][W6E_NPW]` chunk-local pool bitmask (`mask_rows * 64 * 4` B; 4096 rows = 1 MiB).
    pub qmask: Option<Buffer>,
    /// `skip[ceil(mask_rows / 64)][W6E_SKIP_STRIDE]` per-tile visible key-block table (4096 rows = 16 KiB).
    pub skip: Option<Buffer>,
}

impl W6eScr {
    /// Allocate chunk-local `qmask` / `skip` scratch sized to `alloc_m` rows (`1..=W6E_MAX_M`) when `on`.
    pub fn new(dev: &Device, on: bool, alloc_m: usize) -> W6eScr {
        if !on {
            return W6eScr::default();
        }
        assert!(
            (1..=W6E_MAX_M).contains(&alloc_m),
            "{}=1: alloc_m={alloc_m} out of range 1..={W6E_MAX_M}",
            w6e::ENV_W6E_QSA_MASKED
        );
        let qm_bytes = w6e::qmask_bytes_for(alloc_m)
            .unwrap_or_else(|| panic!("W6eScr: qmask bytes overflow for alloc_m={alloc_m}"));
        let sk_bytes = w6e::skip_bytes_for(alloc_m)
            .unwrap_or_else(|| panic!("W6eScr: skip bytes overflow for alloc_m={alloc_m}"));
        W6eScr {
            on: true,
            mask_rows: alloc_m,
            qmask: Some(zbuf(dev, qm_bytes)),
            skip: Some(zbuf(dev, sk_bytes)),
        }
    }
}

impl Kern {
    /// Fallible `wave6e_qsa.metal` compilation + TG-limit check (atomic: inserts all pipelines or none).
    pub fn try_bind_wave6e(&mut self, dev: &Device, on: bool) -> std::result::Result<(), String> {
        if !on {
            return Ok(());
        }
        let cfg = crate::model_cfg::global_cfg();
        let topk = crate::qsa::topk();
        w6e::validate_shape(
            (cfg.qsa_qh, cfg.qsa_kvh, cfg.qsa_hd, cfg.qsa_rot),
            tmax(),
            topk,
        )
        .and_then(|()| w6e::validate_ix_shape(cfg))
        .map_err(|e| format!("{}=1: {e}", w6e::ENV_W6E_QSA_MASKED))?;
        let kb = kvb_mtp();
        let opts = CompileOptions::new();
        opts.set_fast_math_enabled(false);
        let src = crate::qsa::wave6e_msl::wave6e_library_src(cfg, topk, kb);
        let lib = dev
            .new_library_with_source(&src, &opts)
            .map_err(|e| format!("Wave 6E MSL: {e}"))?;
        let mut names: Vec<String> = W6E_KERNELS.iter().map(|n| n.to_string()).collect();
        if kb {
            names.push(format!("{W6E_ATTN_KERNEL}_kb"));
        }
        let mut built = Vec::with_capacity(names.len());
        for n in names {
            let f = lib
                .get_function(&n, None)
                .map_err(|e| format!("{n}: {e}"))?;
            let p = dev
                .new_compute_pipeline_state_with_function(&f)
                .map_err(|e| format!("{n}: {e}"))?;
            let need = w6e::required_threads(&n);
            if p.max_total_threads_per_threadgroup() < need {
                return Err(format!(
                    "{n}: max {} threads/TG < {need}",
                    p.max_total_threads_per_threadgroup()
                ));
            }
            built.push((n, p));
        }
        for (n, p) in built {
            self.ps.insert(n, p);
        }
        Ok(())
    }

    /// Compile `wave6e_qsa.metal` and bind both kernels (plus the `_kb` attention copy under `kvb_mtp`); no-op when
    /// off. A compile / shape failure panics inside the loader's `catch_unwind` (an open `Err`, never a fallback).
    pub fn bind_wave6e(&mut self, dev: &Device, on: bool) {
        self.try_bind_wave6e(dev, on)
            .unwrap_or_else(|e| panic!("{e}"));
    }
}

impl<'a> Enc<'a> {
    /// Wave 6E-1 dense masked prefill attention over the whole chunk `[0, mt)`. Returns false (nothing dispatched)
    /// when the toggle is off or the chunk attends more than `W6E_QSA_MASKED_MAX_KV` keys.
    pub(super) fn w6e_attn(&self, s: &Scr, ly: &Layer, pos: usize, mt: usize) -> bool {
        if !s.w6e.on || !w6e::eligible(pos, 0, mt) {
            return false;
        }
        self.w6e_attn_dispatch(s, ly, pos, mt, (0, mt), false);
        true
    }

    /// Scratch / pipeline lookup shared by both Wave 6E dispatches; callers panic on `Err` (never a silent fallback).
    fn w6e_scratch<'s>(
        &self,
        s: &'s Scr,
        pipes: &[&str],
        need_rows: usize,
    ) -> Result<(&'s Buffer, &'s Buffer), String> {
        if !s.w6e.on {
            return Err(format!("{} is off", w6e::ENV_W6E_QSA_MASKED));
        }
        if let Some(n) = pipes.iter().find(|n| !self.k.ps.contains_key(**n)) {
            return Err(format!("pipeline `{n}` missing"));
        }
        let (Some(qm), Some(sk)) = (&s.w6e.qmask, &s.w6e.skip) else {
            return Err("qmask / skip scratch missing".into());
        };
        if !(1..=W6E_MASK_ROWS).contains(&need_rows) || need_rows > s.w6e.mask_rows {
            return Err(format!(
                "mask rows {need_rows} outside allocated {} (max {W6E_MASK_ROWS})",
                s.w6e.mask_rows
            ));
        }
        let want_qm = w6e::qmask_bytes_for(need_rows).ok_or("qmask size overflow")?;
        let want_sk = w6e::skip_bytes_for(need_rows).ok_or("skip size overflow")?;
        if (qm.length() as usize) < want_qm || (sk.length() as usize) < want_sk {
            return Err(format!(
                "qmask / skip scratch short ({} / {} B < {want_qm} / {want_sk} B)",
                qm.length(),
                sk.length()
            ));
        }
        Ok((qm, sk))
    }

    /// Wave 6F-1: build chunk-local `qmask[sub_off .. sub_off + sub_m]` and `skip[sub_off / 64]` for one QSA
    /// sub-batch (`s.isel` holds its sub-batch-local top-k rows; dense rows never read it). The attention itself runs
    /// once per chunk afterwards ([`Self::w6e_attn_dispatch`] over the eligible prefix).
    #[allow(dead_code)]
    pub(super) fn w6e_mask(&self, s: &Scr, pos: usize, sub: (usize, usize)) {
        let (sub_off, sub_m) = sub;
        let fail = |why: String| -> ! {
            panic!("ADR-0003 Wave 6E masked QSA mask build ({}=1, pos={pos}, rows={sub_off}+{sub_m}): {why}; refusing to fall back to k_attn_pf_qsa_g", w6e::ENV_W6E_QSA_MASKED)
        };
        let end_rows = match sub_off.checked_add(sub_m) {
            Some(r) => r,
            None => fail("sub_off + sub_m overflow".into()),
        };
        let (qm, sk) = match self.w6e_scratch(s, &[W6E_MASK_KERNEL], end_rows) {
            Ok(b) => b,
            Err(why) => fail(why),
        };
        if !(1..=crate::prefill::QSA_PF_SUB).contains(&sub_m) || sub_off % W6E_BQ != 0 {
            fail(format!(
                "needs 1 <= sub_m <= {} and sub_off % {W6E_BQ} == 0",
                crate::prefill::QSA_PF_SUB
            ));
        }
        if end_rows > W6E_MASK_ROWS || !w6e::eligible(pos, sub_off, sub_m) {
            fail(format!(
                "outside {W6E_MASK_ROWS} mask rows or {} keys",
                w6e::W6E_QSA_MASKED_MAX_KV
            ));
        }
        let ctl = (&*s.ctl, (4 * CTLW * pos) as u64);
        let e = self.b(W6E_MASK_KERNEL);
        e.set_compute_pipeline_state(&self.k.ps[W6E_MASK_KERNEL]);
        for (i, (b, o)) in [(&*s.isel, 0u64), (qm, 0), (sk, 0), ctl]
            .into_iter()
            .enumerate()
        {
            e.set_buffer(i as u64, Some(b), o);
        }
        let cfg_m = [sub_off as u32, sub_m as u32, sub_off as u32, 0u32];
        e.set_bytes(4, 16, cfg_m.as_ptr() as *const _);
        e.dispatch_thread_groups(
            MTLSize::new(sub_m.div_ceil(W6E_BQ) as u64, 1, 1),
            MTLSize::new(256, 1, 1),
        );
    }

    /// `k_attn_pf_qsa_masked_w6e` over chunk rows `sub = (sub_off, rows)`: the whole dense chunk, or (`sparse`) the
    /// whole eligible prefix `(0, n_elig)` whose masks [`Self::w6e_mask`] built. Panics on any contract violation.
    pub(super) fn w6e_attn_dispatch(
        &self,
        s: &Scr,
        ly: &Layer,
        pos: usize,
        mt: usize,
        sub: (usize, usize),
        sparse: bool,
    ) {
        let (sub_off, rows) = sub;
        let fail = |why: String| -> ! {
            panic!("ADR-0003 Wave 6E masked QSA prefill ({}=1, pos={pos}, rows={sub_off}+{rows}): {why}; refusing to fall back to k_attn_pf_dense / k_attn_pf_qsa_g", w6e::ENV_W6E_QSA_MASKED)
        };
        let Mix::Attn { qn, kc, vc, .. } = &ly.mix else {
            unreachable!("w6e_attn_dispatch: not an attention layer")
        };
        let ka = akn(ly.idx, W6E_ATTN_KERNEL);
        let need_rows = if sparse { rows } else { 1 };
        let (qm, sk) = match self.w6e_scratch(s, &[W6E_MASK_KERNEL, ka.as_str()], need_rows) {
            Ok(b) => b,
            Err(why) => fail(why),
        };
        if !w6e::eligible(pos, sub_off, rows) || sub_off + rows > mt {
            fail(format!(
                "outside the chunk or {} keys",
                w6e::W6E_QSA_MASKED_MAX_KV
            ));
        }
        if sparse && (sub_off != 0 || rows > s.w6e.mask_rows || rows > W6E_MASK_ROWS) {
            fail(format!(
                "sparse dispatch must cover chunk rows [0, n <= {})",
                s.w6e.mask_rows.min(W6E_MASK_ROWS)
            ));
        }
        let qqh = crate::model_cfg::global_cfg().qsa_qh;
        let ctl = (&*s.ctl, (4 * CTLW * pos) as u64);
        let tiles = rows.div_ceil(W6E_BQ) as u64;
        let e = self.b(&ka);
        e.set_compute_pipeline_state(&self.k.ps[&ka]);
        let a: &BufferRef = &ly.a;
        for (i, b, o) in [
            (0, &*s.proj, 0u64),
            (1, a, *qn),
            (3, kc, 0),
            (4, vc, 0),
            (5, &*s.xo, 0),
            (6, ctl.0, ctl.1),
            (8, qm, 0),
            (9, sk, 0),
        ] {
            e.set_buffer(i, Some(b), o);
        }
        let cfg_a = [sub_off as u32, mt as u32, rows as u32, sparse as u32];
        e.set_bytes(7, 16, cfg_a.as_ptr() as *const _);
        e.dispatch_thread_groups(MTLSize::new(tiles, qqh as u64, 1), MTLSize::new(256, 1, 1));
    }
}
