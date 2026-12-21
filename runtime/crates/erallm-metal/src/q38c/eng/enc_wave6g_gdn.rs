//! ADR-0003 Metal Wave 6G-1 / Wave 6L-1 host side (`ERALLM_METAL_WAVE6_GDN_WY=1`): opt-in scratch
//! (`W6gGdnScr`) and standalone `wave6g_gdn_wy.metal` pipeline binding (`Kern::bind_wave6g_gdn`).
//! Dispatch goes exclusively through `crate::gdn_wy::encode_pipe_gdn` on the primary `(DV / 16, HV, 1)` grid.
//!
//! With the toggle off nothing here compiles, allocates, or dispatches. With it on, any missing pipeline,
//! short scratch, or invalid dispatch panics rather than silently falling back to `k_gdn_prefill_pf_fp32_r4`.

use super::*;
use crate::gdn_wy::{self as w6g, W6gGdnPlan, W6G_KERNELS, W6G_THREADS};

/// Wave 6G-1 session state: open-validated toggle plus its 6 FP32 chunk buffers (all `Some` iff `on`).
#[derive(Default)]
pub struct W6gGdnScr {
    pub on: bool,
    pub alloc_m: usize,
    pub u: Option<Buffer>,
    pub w: Option<Buffer>,
    pub qs: Option<Buffer>,
    pub kd: Option<Buffer>,
    pub mqk: Option<Buffer>,
    pub glast: Option<Buffer>,
}

impl W6gGdnScr {
    /// Allocate the 6 WY scratch buffers iff `on`; zero allocation when off.
    pub fn new(dev: &Device, on: bool, alloc_m: usize) -> W6gGdnScr {
        if !on {
            return W6gGdnScr::default();
        }
        let cfg = crate::model_cfg::global_cfg();
        let plan = W6gGdnPlan::new(cfg.gdn_vh, cfg.gdn_kd, cfg.gdn_vd_head, alloc_m)
            .unwrap_or_else(|e| panic!("{}=1 W6gGdnScr: {e}", w6g::ENV_W6G_GDN_WY));
        W6gGdnScr {
            on: true,
            alloc_m,
            u: Some(zbuf(dev, plan.u_bytes)),
            w: Some(zbuf(dev, plan.w_bytes)),
            qs: Some(zbuf(dev, plan.qs_bytes)),
            kd: Some(zbuf(dev, plan.kd_bytes)),
            mqk: Some(zbuf(dev, plan.mqk_bytes)),
            glast: Some(zbuf(dev, plan.glast_bytes)),
        }
    }

    /// Step-transient buffers for `scr_transient_bufs` / `MTLResidencySet` / `memrep`; empty when off.
    pub fn bufs(&self) -> Vec<&Buffer> {
        [&self.u, &self.w, &self.qs, &self.kd, &self.mqk, &self.glast]
            .into_iter()
            .flatten()
            .collect()
    }

    /// Whether `plan.alloc_m <= self.alloc_m` and every scratch buffer is allocated and large enough for `plan`.
    pub fn covers(&self, plan: &W6gGdnPlan) -> bool {
        let len = |b: &Option<Buffer>| b.as_ref().map(|buf| buf.length() as usize);
        plan.fits(
            self.alloc_m,
            [
                len(&self.u),
                len(&self.w),
                len(&self.qs),
                len(&self.kd),
                len(&self.mqk),
                len(&self.glast),
            ],
        )
    }
}

impl Kern {
    /// Fallible `wave6g_gdn_wy.metal` compilation + TG-limit check (atomic: inserts all pipelines or none).
    pub fn try_bind_wave6g_gdn(
        &mut self,
        dev: &Device,
        on: bool,
    ) -> std::result::Result<(), String> {
        if !on {
            return Ok(());
        }
        let cfg = crate::model_cfg::global_cfg();
        w6g::validate_shape(cfg).map_err(|e| format!("{}=1: {e}", w6g::ENV_W6G_GDN_WY))?;
        let opts = CompileOptions::new();
        opts.set_fast_math_enabled(false);
        let src = w6g::wave6g_gdn_wy_library_src(cfg);
        let lib = dev
            .new_library_with_source(&src, &opts)
            .map_err(|e| format!("Wave 6G-1 GDN WY MSL: {e}"))?;
        let mut built = Vec::with_capacity(W6G_KERNELS.len());
        for n in W6G_KERNELS {
            let f = lib.get_function(n, None).map_err(|e| format!("{n}: {e}"))?;
            let p = dev
                .new_compute_pipeline_state_with_function(&f)
                .map_err(|e| format!("{n}: {e}"))?;
            let max = p.max_total_threads_per_threadgroup() as usize;
            if max < W6G_THREADS {
                return Err(format!("{n}: max {max} threads/TG < {W6G_THREADS}"));
            }
            built.push((n.to_string(), p));
        }
        for (n, p) in built {
            self.ps.insert(n, p);
        }
        Ok(())
    }

    /// Compile `wave6g_gdn_wy.metal` and bind both kernels when `on`; no-op when off.
    /// Any compile / shape failure panics inside the loader's `catch_unwind` (never a fallback).
    pub fn bind_wave6g_gdn(&mut self, dev: &Device, on: bool) {
        self.try_bind_wave6g_gdn(dev, on)
            .unwrap_or_else(|e| panic!("{e}"));
    }
}
