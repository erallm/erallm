//! ADR-0003 Metal Wave 6C host side (`ERALLM_METAL_WAVE6_HC_PF=1`): the opt-in `wave6_hc.metal` pipelines
//! (`Kern::bind_wave6c`) and the HC4 prefill dispatch chain (`Enc::hc_w6_pf`). With the toggle off nothing here
//! compiles or dispatches. With it on, every prefill HC of `M > 6` rows takes this path or panics with a
//! diagnostic: there is no silent fallback to `k_hc2_{nd,mo}_a8_pf`.

use super::*;
use crate::hc2m16::wave6_hc::{self as w6c, DOWN, KERNELS, UP, WR_NORM};
use crate::hc2m16::wave6_hc_cfg::{check_capacity, HcPfLayout, HcPfScrBytes};

impl Kern {
    /// Fallible `wave6_hc.metal` compilation + TG-limit check (atomic: inserts all 3 pipelines or none).
    pub fn try_bind_wave6c(
        &mut self,
        dev: &Device,
        hc_pf: bool,
    ) -> std::result::Result<(), String> {
        if !hc_pf {
            return Ok(());
        }
        let cfg = crate::model_cfg::global_cfg();
        w6c::validate_shape(cfg.d, cfg.hc_lr, cfg.hc)?;
        let opts = CompileOptions::new();
        opts.set_fast_math_enabled(false);
        let lib = dev
            .new_library_with_source(&w6c::msl_for(cfg.d, cfg.hc_lr, cfg.eps), &opts)
            .map_err(|e| format!("Wave 6C MSL: {e}"))?;
        let threads = [w6c::WR_NORM_THREADS, w6c::DOWN_THREADS, w6c::UP_THREADS];
        let mut built = Vec::with_capacity(KERNELS.len());
        for (n, want) in KERNELS.into_iter().zip(threads) {
            let f = lib.get_function(n, None).map_err(|e| format!("{n}: {e}"))?;
            let p = dev
                .new_compute_pipeline_state_with_function(&f)
                .map_err(|e| format!("{n}: {e}"))?;
            let max = p.max_total_threads_per_threadgroup() as usize;
            if max < want {
                return Err(format!(
                    "{n}: pipeline allows {max} threads per threadgroup < {want} dispatched"
                ));
            }
            built.push((n.to_string(), p));
        }
        for (n, p) in built {
            self.ps.insert(n, p);
        }
        Ok(())
    }

    /// Compile `wave6_hc.metal` when `hc_pf` (no-op otherwise). The open already rejected unsupported shapes with
    /// `Config` (`w6c_open_check`); the panic here is the last-line guard.
    pub fn bind_wave6c(&mut self, dev: &Device, hc_pf: bool) {
        self.try_bind_wave6c(dev, hc_pf)
            .unwrap_or_else(|e| panic!("{e}"));
    }

    /// Whether pipeline `name` was compiled into this `Kern`.
    pub fn has_pipeline(&self, name: &str) -> bool {
        self.ps.contains_key(name)
    }
}

impl Scr {
    /// Byte lengths of the scratch buffers the Wave 6C kernels touch.
    pub fn w6c_scr_bytes(&self) -> HcPfScrBytes {
        HcPfScrBytes {
            h: self.h.length(),
            n: self.n.length(),
            part: self.part.length(),
            blk: self.blk.length(),
            mixed: self.mixed.length(),
            inj: self.inj.length(),
            br: self.stq_br.length(),
        }
    }
}

/// Bind `bufs` at buffer slots `0..bufs.len()`.
fn bind(e: &ComputeCommandEncoderRef, bufs: &[(&BufferRef, u64)]) {
    for (i, (b, o)) in bufs.iter().enumerate() {
        e.set_buffer(i as u64, Some(b), *o);
    }
}

impl<'a> Enc<'a> {
    /// Wave 6C route for an `mt`-row HC: the session toggle plus the M2 `*_pf` prefill dispatch (`M > 6`).
    pub(super) fn w6c_hc_on(&self, s: &Scr, mt: usize) -> bool {
        s.w6c_hc_pf && mt > 1 && self.use_pf(mt)
    }

    /// Wave 6C HC4 prefill for `mt` rows: `k_hc_w6_wr_norm` -> `k_hc_w6_down_h16` -> `k_hc_w6_up_h16`. `wr`:
    /// `(br, prev_inj)` of the fused STQ residual write (`h += br * prev_inj`, replacing `k_stq_hc_write`).
    /// Panics (never falls back) on a missing pipeline, non-`a8` HC weights, or short scratch.
    pub(super) fn hc_w6_pf(
        &self,
        s: &Scr,
        a: &BufferRef,
        w: &HcW,
        mt: usize,
        wr: Option<(&BufferRef, &BufferRef)>,
    ) {
        let cfg = crate::model_cfg::global_cfg();
        let (d, low) = (cfg.d, cfg.hc_lr);
        let fail = |why: String| -> ! {
            panic!("ADR-0003 Wave 6C HC prefill (ERALLM_METAL_WAVE6_HC_PF=1, M={mt}): {why}; refusing to fall back to k_hc2_*_a8_pf")
        };
        if let Some(n) = KERNELS.iter().find(|n| !self.k.ps.contains_key(**n)) {
            fail(format!("pipeline `{n}` missing"));
        }
        if !(w.cm && self.k.fuse && self.k.hc2) {
            fail(format!(
                "HC weights must be a8 MMA8 chunk-major with fused HC2 (cm={}, fuse={}, hc2={})",
                w.cm, self.k.fuse, self.k.hc2
            ));
        }
        let mut bytes = s.w6c_scr_bytes();
        if let Some((br, inj)) = wr {
            bytes.br = br.length();
            bytes.inj = bytes.inj.min(inj.length());
        } else {
            bytes.br = u64::MAX;
        }
        if let Err(e) = check_capacity(d, low, mt, &bytes) {
            fail(e);
        }
        let l = HcPfLayout::new(d, low, mt);
        let (m32, gy) = (mt as u32, mt.div_ceil(w6c::MTILE) as u64);
        let tg = |n: usize| MTLSize::new(n as u64, 1, 1);
        // 1. fused residual write + RMSNorm + n_h16 / xg_down / blkp
        let (br, pinj, has_wr) = match wr {
            Some((br, inj)) => (br, inj, 1u32),
            None => (&*s.h, &*s.h, 0u32),
        };
        let e = self.b(WR_NORM);
        e.set_compute_pipeline_state(&self.k.ps[WR_NORM]);
        bind(
            e,
            &[
                (&s.h, 0),
                (br, 0),
                (pinj, 0),
                (a, w.norm),
                (a, w.inj),
                (&s.n, 0),
                (&s.blk, 0),
            ],
        );
        let c4 = [m32, has_wr, l.xg_down_off_f32(), 0u32];
        e.set_bytes(7, 16, c4.as_ptr() as *const _);
        e.dispatch_thread_groups(MTLSize::new(4, mt as u64, 1), tg(w6c::WR_NORM_THREADS));
        // ADR-0003 Wave 6I-1: `MPS_PF=1` replaces DOWN + UP for mt >= 64 using MPSMatrixMultiplication.
        if let Some(mps) = crate::mps_pf::require_scr(s.mps_pf_on, s.mps_pf.as_ref(), "HC2 prefill")
        {
            if mt >= crate::mps_pf::MPS_PF_MIN_M {
                self.hc_w6i_mps_pf(s, mps, a, w, mt);
                return;
            }
        }
        // 2. down projection (64 tokens x 64 rows x whole FH per 128-thread threadgroup) + silu -> m_h16 / xg_up
        let e = self.b(DOWN);
        e.set_compute_pipeline_state(&self.k.ps[DOWN]);
        bind(
            e,
            &[
                (&s.n, 0),
                (&s.n, l.xg_down_off),
                (a, w.down.q),
                (a, w.down.sb),
                (&s.part, 0),
                (&s.part, l.xg_up_off),
            ],
        );
        e.set_bytes(6, 4, &m32 as *const u32 as *const _);
        e.dispatch_thread_groups(
            MTLSize::new((low / 64) as u64, gy, 1),
            tg(w6c::DOWN_THREADS),
        );
        // 3. up projection (64 tokens x 4 streams x 32 rows per 256-thread threadgroup) + gate mix -> mixed / inj
        let e = self.b(UP);
        e.set_compute_pipeline_state(&self.k.ps[UP]);
        bind(
            e,
            &[
                (&s.part, 0),
                (&s.part, l.xg_up_off),
                (a, w.up.q),
                (a, w.up.sb),
                (&s.n, 0),
                (&s.blk, 0),
                (&s.mixed, 0),
                (&s.inj, 0),
            ],
        );
        e.set_bytes(8, 4, &m32 as *const u32 as *const _);
        e.dispatch_thread_groups(MTLSize::new((d / 32) as u64, gy, 1), tg(w6c::UP_THREADS));
    }
}
