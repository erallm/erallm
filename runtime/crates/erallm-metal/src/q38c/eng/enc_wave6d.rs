//! ADR-0003 Metal Wave 6D host side: the opt-in `wave6d_smat.metal` pipelines (`W6dScr`), the dense K6 prefill
//! dispatch (`ERALLM_METAL_WAVE6_K6_SMAT=1`), and the MoE MMA selection inside the Wave 6A whole-chunk path
//! (`ERALLM_METAL_WAVE6_MOE_SMAT=1`). With both toggles unset nothing here compiles or dispatches.
//! A selected kernel whose pipeline is missing panics (fail-fast), never a silent fallback to the replaced kernel.

use super::*;
use crate::stq_kern::msl_wave6d_smat::{w6d_k6_grid, w6d_threads, W6D_K6_THREADS};
use crate::stq_kern::wave6d_cfg::{Wave6dCfg, ENV_W6D_K6_SMAT, ENV_W6D_MOE_SMAT};

/// Opt-in Wave 6D state: the validated toggles of this session plus the pipelines they select.
#[derive(Default)]
pub struct W6dScr {
    /// `ERALLM_METAL_WAVE6_K6_SMAT=1` (validated at open).
    pub k6_smat: bool,
    /// `ERALLM_METAL_WAVE6_MOE_SMAT=1` (validated at open).
    pub moe_smat: bool,
    ps: HashMap<String, ComputePipelineState>,
}

std::thread_local! {
    static PREBOUND_W6D: std::cell::RefCell<Option<W6dScr>> = const { std::cell::RefCell::new(None) };
}

/// Thread-local RAII guard passing a pre-compiled `W6dScr` into `Scr::with_waves` without recompiling.
pub(crate) struct PreboundW6dGuard;

impl PreboundW6dGuard {
    pub(crate) fn install(scr: W6dScr) -> Self {
        PREBOUND_W6D.with(|slot| *slot.borrow_mut() = Some(scr));
        Self
    }
}

impl Drop for PreboundW6dGuard {
    fn drop(&mut self) {
        PREBOUND_W6D.with(|slot| {
            slot.borrow_mut().take();
        });
    }
}

impl W6dScr {
    /// Fallible `wave6d_smat.metal` compilation and pipeline/TG-limit validation.
    pub fn try_new(dev: &Device, w6d: &Wave6dCfg) -> std::result::Result<W6dScr, String> {
        if !w6d.any() {
            return Ok(W6dScr::default());
        }
        let cfg = crate::model_cfg::global_cfg();
        if !stq_on() {
            return Err("ADR-0003 Wave 6D toggles require an STQ (trellis-w15) session".into());
        }
        if !crate::prefill::prefill_pf_on() {
            return Err(format!(
                "{}=1 requires the M2 `*_pf` prefill (Q38_PREFILL_PF=0)",
                w6d.flag()
            ));
        }
        let opts = CompileOptions::new();
        opts.set_fast_math_enabled(false);
        let lib = dev
            .new_library_with_source(&crate::stq_kern::wave6d_smat_library_src(cfg), &opts)
            .map_err(|e| format!("Wave 6D MSL: {e}"))?;
        let mut ps = HashMap::new();
        for n in w6d_kernels(w6d) {
            let f = lib.get_function(n, None).map_err(|e| format!("{n}: {e}"))?;
            let p = dev
                .new_compute_pipeline_state_with_function(&f)
                .map_err(|e| format!("{n}: {e}"))?;
            let need = w6d_threads(n);
            if p.max_total_threads_per_threadgroup() < need {
                return Err(format!(
                    "{n}: max {} threads/TG < {need}",
                    p.max_total_threads_per_threadgroup()
                ));
            }
            ps.insert(n.to_string(), p);
        }
        Ok(W6dScr {
            k6_smat: w6d.k6_smat,
            moe_smat: w6d.moe_smat,
            ps,
        })
    }

    /// Compile `wave6d_smat.metal` and build the pipelines the toggles select (reusing any
    /// thread-local prebound `W6dScr` installed by the tri-state open path).
    pub fn new(dev: &Device, w6d: &Wave6dCfg) -> W6dScr {
        if let Some(pre) = PREBOUND_W6D.with(|slot| slot.borrow_mut().take()) {
            return pre;
        }
        Self::try_new(dev, w6d).unwrap_or_else(|e| panic!("{e}"))
    }

    /// A compiled Wave 6D pipeline (panics if the toggle that selects it is off for this session).
    pub fn pipe(&self, name: &str) -> &ComputePipelineState {
        self.ps
            .get(name)
            .unwrap_or_else(|| panic!("Wave 6D pipeline {name} not compiled for this session"))
    }

    /// The `(gate/up, down)` MoE MMA kernels of the Wave 6A whole-chunk path.
    pub fn moe_mma_names(&self) -> (&'static str, &'static str) {
        if self.moe_smat {
            ("k_stq_egu_smat_w6d", "k_stq_edn_smat_w6d")
        } else {
            ("k_stq_egu_mma_h_m32_w6", "k_stq_edn_mma_h_m32_w6")
        }
    }
}

/// Kernels compiled into pipelines for `w6d` (only the selected ones).
pub fn w6d_kernels(w6d: &Wave6dCfg) -> Vec<&'static str> {
    let mut v = Vec::with_capacity(3);
    if w6d.k6_smat {
        v.push("k_stq_k6_smat_w6d");
    }
    if w6d.moe_smat {
        v.extend(["k_stq_egu_smat_w6d", "k_stq_edn_smat_w6d"]);
    }
    v
}

/// Pipeline of a MoE kernel on the Wave 6A whole-chunk path: `*_w6d` from `W6dScr`, else `W6Scr`.
pub(super) fn w6_moe_pipe<'s>(s: &'s Scr, name: &str) -> &'s ComputePipelineState {
    if name.ends_with("_w6d") {
        assert!(s.w6d.moe_smat, "{ENV_W6D_MOE_SMAT}=0 but {name} selected");
        s.w6d.pipe(name)
    } else {
        s.w6.pipe(name)
    }
}

impl<'a> Enc<'a> {
    /// Wave 6D dense K6 prefill (`ERALLM_METAL_WAVE6_K6_SMAT=1`, M2 `*_pf` dispatch): `k_stq_h128_pre_pf` ->
    /// `k_stq_k6_smat_w6d` (bindings of `k_stq_k6_mma_pf`; grid `(N / 128, ceil(M / 64))` x 256 threads).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn w6d_k6_smat(
        &self,
        s: &Scr,
        a: &BufferRef,
        m: &StqM,
        x: (&BufferRef, u64),
        (x_stride, x_ksliced): (usize, bool),
        y: (&BufferRef, u64),
        (y_stride, y_col_off): (usize, usize),
        mt: usize,
    ) {
        assert!(s.w6d.k6_smat, "w6d_k6_smat: {ENV_W6D_K6_SMAT}=0");
        // Astra R1 B1/M1: `stq_xp` capacity and every 32-bit index / ABI scalar checked before either dispatch.
        let abi = crate::stq_kern::wave6d_cfg::w6d_k6_abi(
            (m.k, m.n, mt),
            (x_stride, x_ksliced),
            (y_stride, y_col_off),
            s.stq_xp.length(),
        )
        .unwrap_or_else(|e| panic!("{e}"));
        let (ntg, gy) = w6d_k6_grid(m.n, mt);
        let pre = self.k.ps.get("k_stq_h128_pre_pf").unwrap_or_else(|| {
            panic!("{ENV_W6D_K6_SMAT}=1 requires the M2 `k_stq_h128_pre_pf` pipeline")
        });
        {
            let e = self.b("k_stq_h128_pre_pf");
            e.set_compute_pipeline_state(pre);
            e.set_buffer(0, Some(x.0), x.1);
            e.set_buffer(1, Some(a), m.suh);
            e.set_buffer(2, Some(&s.stq_xp), 0);
            e.set_bytes(3, 16, abi.pre.as_ptr() as *const _);
            e.dispatch_thread_groups(
                MTLSize::new((m.k / 128) as u64, mt.div_ceil(4) as u64, 1),
                MTLSize::new(128, 1, 1),
            );
        }
        let n = "k_stq_k6_smat_w6d";
        let e = self.b(n);
        e.set_compute_pipeline_state(s.w6d.pipe(n));
        e.set_buffer(0, Some(a), m.trellis);
        e.set_buffer(1, Some(&s.stq_xp), 0);
        e.set_buffer(2, Some(a), m.svh);
        e.set_buffer(3, Some(y.0), y.1);
        e.set_bytes(4, 16, abi.dims.as_ptr() as *const _);
        e.set_bytes(5, 16, abi.opts.as_ptr() as *const _);
        e.dispatch_thread_groups(
            MTLSize::new(ntg as u64, gy as u64, 1),
            MTLSize::new(W6D_K6_THREADS, 1, 1),
        );
    }
}
