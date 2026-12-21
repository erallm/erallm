//! ADR-0003 Metal Wave 6A host side: the opt-in `wave6a.metal` pipelines + planner scratch (`W6Scr`), the
//! whole-chunk routed MoE prefill (`ERALLM_METAL_WAVE6_PF_MOE2048=1`), and the TG-staged K6 GEMM selection
//! (`ERALLM_METAL_WAVE6_DENSE_SMEM=1`). With both toggles unset nothing here compiles, allocates, or dispatches.

use super::*;
use crate::stq_kern::msl_prefill_wave6::{self as w6k, W6MoePlan};
use crate::wave2::{Wave6aCfg, ENV_W6_PF_MOE2048};

/// Opt-in Wave 6A scratch: the `wave6a.metal` pipelines (compiled only when a toggle is set) and the MoE planner
/// buffers (only with `ERALLM_METAL_WAVE6_PF_MOE2048=1`).
#[derive(Default)]
pub struct W6Scr {
    pub moe: Option<W6Moe>,
    ps: HashMap<String, ComputePipelineState>,
}

/// Whole-chunk MoE planner buffers (`W6MoePlan` sizes); the sorted FP16 inputs alias `Scr::pd` / `Scr::gu`.
pub struct W6Moe {
    pub plan: W6MoePlan,
    pub rank: Buffer,
    pub blk: Buffer,
    pub sorted: Buffer,
    pub tiles: Buffer,
    pub meta: Buffer,
    pub ia: Buffer,
    pub sc: Buffer,
}

std::thread_local! {
    static PREBOUND_W6A: std::cell::RefCell<Option<W6Scr>> = const { std::cell::RefCell::new(None) };
}

/// Thread-local RAII guard passing a pre-compiled `W6Scr` into `Scr::with_waves` without recompiling.
pub(crate) struct PreboundW6aGuard;

impl PreboundW6aGuard {
    pub(crate) fn install(scr: W6Scr) -> Self {
        PREBOUND_W6A.with(|slot| *slot.borrow_mut() = Some(scr));
        Self
    }
}

impl Drop for PreboundW6aGuard {
    fn drop(&mut self) {
        PREBOUND_W6A.with(|slot| {
            slot.borrow_mut().take();
        });
    }
}

impl W6Scr {
    /// Fallible `wave6a.metal` compilation and planner allocation for `mo` MoE rows.
    pub fn try_new(dev: &Device, w6: &Wave6aCfg, mo: usize) -> std::result::Result<W6Scr, String> {
        if !w6.pf_moe2048 && !w6.dense_smem {
            return Ok(W6Scr::default());
        }
        let cfg = crate::model_cfg::global_cfg();
        if !stq_on() {
            return Err("ADR-0003 Wave 6A toggles require an STQ (trellis-w15) session".into());
        }
        w6k::w6_validate_shape(cfg)?;
        if w6.pf_moe2048 && !crate::prefill::prefill_pf_on() {
            return Err(format!(
                "{ENV_W6_PF_MOE2048}=1 requires the M2 `*_pf` prefill (Q38_PREFILL_PF=0)"
            ));
        }
        let opts = CompileOptions::new();
        opts.set_fast_math_enabled(false);
        let lib = dev
            .new_library_with_source(&crate::stq_kern::wave6a_library_src(cfg), &opts)
            .map_err(|e| format!("Wave 6A MSL: {e}"))?;
        let mut ps = HashMap::new();
        for n in crate::stq_kern::WAVE6A_KERNELS {
            let f = lib.get_function(n, None).map_err(|e| format!("{n}: {e}"))?;
            let p = dev
                .new_compute_pipeline_state_with_function(&f)
                .map_err(|e| format!("{n}: {e}"))?;
            ps.insert(n.to_string(), p);
        }
        let moe = w6.pf_moe2048.then(|| {
            let plan = W6MoePlan::new(cfg, mo);
            W6Moe {
                plan,
                rank: zbuf(dev, plan.rank_bytes),
                blk: zbuf(dev, plan.blk_bytes),
                sorted: zbuf(dev, plan.sorted_bytes),
                tiles: zbuf(dev, plan.tiles_bytes),
                meta: zbuf(dev, plan.meta_bytes),
                ia: zbuf(dev, plan.ia_bytes),
                sc: zbuf(dev, plan.sc_bytes),
            }
        });
        Ok(W6Scr { moe, ps })
    }

    /// Compile `wave6a.metal` and allocate the planner for `mo` MoE rows (reusing any thread-local
    /// prebound `W6Scr` installed by the tri-state open path).
    pub fn new(dev: &Device, w6: &Wave6aCfg, mo: usize) -> W6Scr {
        if let Some(pre) = PREBOUND_W6A.with(|slot| slot.borrow_mut().take()) {
            return pre;
        }
        Self::try_new(dev, w6, mo).unwrap_or_else(|e| panic!("{e}"))
    }

    /// A compiled Wave 6A pipeline (panics if the library was not compiled for this session).
    pub fn pipe(&self, name: &str) -> &ComputePipelineState {
        self.ps
            .get(name)
            .unwrap_or_else(|| panic!("Wave 6A pipeline {name} not compiled for this session"))
    }

    /// Whether the Wave 6A pipeline `name` was compiled for this session.
    pub fn has(&self, name: &str) -> bool {
        self.ps.contains_key(name)
    }

    /// Step-transient buffers (memory report / residency set); empty with both toggles unset.
    pub fn bufs(&self) -> Vec<&Buffer> {
        self.moe
            .iter()
            .flat_map(|m| [&m.rank, &m.blk, &m.sorted, &m.tiles, &m.meta, &m.ia, &m.sc])
            .collect()
    }
}

/// Bind `bufs` at buffer slots `0..bufs.len()`.
fn bind_all(e: &ComputeCommandEncoderRef, bufs: &[(&BufferRef, u64)]) {
    for (i, (b, o)) in bufs.iter().enumerate() {
        e.set_buffer(i as u64, Some(b), *o);
    }
}

impl<'a> Enc<'a> {
    /// Whole-chunk MoE gate (`ERALLM_METAL_WAVE6_PF_MOE2048=1`, M2 `*_pf` prefill, `mt > 6`). With the toggle on,
    /// a chunk the session cannot run in one pass is a hard error, never a silent 256-row sub-batch fallback.
    /// `M <= 6` keeps the intentional small-M route; `pf_on == false` with `M > 6` is a hard error (open rejects it).
    pub(super) fn w6_moe_on(&self, s: &Scr, mt: usize, pf_on: bool) -> bool {
        if !s.w6cfg.pf_moe2048 || mt <= 6 {
            return false;
        }
        assert!(
            pf_on,
            "{ENV_W6_PF_MOE2048}=1: M={mt} prefill without the M2 `*_pf` path (Q38_PREFILL_PF=0)"
        );
        let topk = crate::model_cfg::global_cfg().topk;
        let m = s.w6.moe.as_ref().unwrap_or_else(|| {
            panic!("{ENV_W6_PF_MOE2048}=1: Wave 6A MoE planner scratch missing")
        });
        assert!(
            mt <= w6k::W6_MAX_M && mt * topk <= m.plan.slot_cap,
            "{ENV_W6_PF_MOE2048}=1: chunk rows {mt} exceed the Wave 6A MoE scratch ({} slots, cap {})",
            m.plan.slot_cap,
            w6k::W6_MAX_M
        );
        assert!(
            self.k.ps.contains_key("k_stq_egu_mma_pf") && self.k.ps.contains_key("k_rtr_topk_pf"),
            "{ENV_W6_PF_MOE2048}=1 requires the M2 `*_pf` STQ prefill kernels"
        );
        true
    }

    /// Wave 6A routed MoE for the whole chunk (router already wrote `eid`): 2-pass GPU planner -> sorted FP16
    /// gate/up rows (in `pd`) -> `k_stq_egu_mma_h_m32_w6` -> SwiGLU (into `pd`) -> sorted FP16 down rows (in `gu`)
    /// -> `k_stq_edn_mma_h_m32_w6` (into `pd`). Every dispatch is barrier-separated, so the aliases never overlap.
    pub(super) fn w6_moe_routed(
        &self,
        s: &Scr,
        a: &BufferRef,
        sp: &StqPe,
        x: (&BufferRef, u64),
        mt: usize,
    ) {
        let mcfg = crate::model_cfg::global_cfg();
        let m =
            s.w6.moe
                .as_ref()
                .expect("w6_moe_routed: requires w6_moe_on");
        let p = m.plan;
        assert!(
            s.pd.length() as usize >= 4 * p.pd_floats && s.gu.length() as usize >= 4 * p.gu_floats,
            "Wave 6A: pd / gu smaller than the planned FP16 aliases"
        );
        if s.w6d.moe_smat {
            let need_xh_dn = p
                .xh_rows
                .checked_mul(mcfg.inter)
                .and_then(|v| v.checked_mul(2))
                .expect("Wave 6K-1 MoE: xh_dn bytes overflow");
            assert!(
                s.proj.length() as usize >= need_xh_dn,
                "Wave 6K-1 MoE: s.proj {} B < xh_dn {need_xh_dn} B; refusing silent fallback",
                s.proj.length()
            );
        }
        let nslots = mt * mcfg.topk;
        let abi = crate::stq_kern::wave6d_cfg::w6_moe_abi(
            mt,
            ne(),
            p.slot_cap,
            p.xh_rows,
            s.w6d.moe_smat,
        )
        .unwrap_or_else(|e| panic!("{e}"));
        {
            let n = "k_stq_moe_count_w6";
            let e = self.b(n);
            e.set_compute_pipeline_state(s.w6.pipe(n));
            bind_all(e, &[(&s.eid, 0), (&m.rank, 0), (&m.blk, 0)]);
            e.set_bytes(3, 16, abi.plan_cfg.as_ptr() as *const _);
            e.dispatch_thread_groups(
                g1(w6k::w6_blocks(nslots)),
                MTLSize::new(w6k::W6_BLK as u64, 1, 1),
            );
        }
        {
            let n = "k_stq_moe_plan_w6";
            let e = self.b(n);
            e.set_compute_pipeline_state(s.w6.pipe(n));
            bind_all(
                e,
                &[
                    (&s.eid, 0),
                    (&m.rank, 0),
                    (&m.blk, 0),
                    (&m.sorted, 0),
                    (&m.tiles, 0),
                    (&m.meta, 0),
                    (&m.ia, 0),
                ],
            );
            e.set_bytes(7, 16, abi.plan_cfg.as_ptr() as *const _);
            e.dispatch_thread_groups(g1(1), MTLSize::new(w6k::W6_PLAN_THREADS as u64, 1, 1));
        }
        let ntiles = (&*m.meta, (4 * w6k::w6_meta_ntiles(mcfg.ne)) as u64);
        let plan: [(&BufferRef, u64); 3] = [(&m.tiles, 0), (&m.sorted, 0), ntiles];
        let (pd, gu, sc) = ((&*s.pd, 0u64), (&*s.gu, 0u64), (&*m.sc, 0u64));
        let run_ia = |name: &str, bufs: &[(&BufferRef, u64)], ia_off: u64, threads: u64| {
            let e = self.b(name);
            e.set_compute_pipeline_state(super::enc_wave6d::w6_moe_pipe(s, name));
            bind_all(e, bufs);
            e.set_bytes(bufs.len() as u64, 16, abi.w6c.as_ptr() as *const _);
            e.dispatch_thread_groups_indirect(&m.ia, ia_off, MTLSize::new(threads, 1, 1));
        };
        let (ia_egu, ia_edn) = (0u64, 16u64);
        let run_ia_w6c =
            |name: &str, bufs: &[(&BufferRef, u64)], ia_off: u64, threads: u64, w6c: &[u32; 4]| {
                let e = self.b(name);
                e.set_compute_pipeline_state(super::enc_wave6d::w6_moe_pipe(s, name));
                bind_all(e, bufs);
                e.set_bytes(bufs.len() as u64, 16, w6c.as_ptr() as *const _);
                e.dispatch_thread_groups_indirect(&m.ia, ia_off, MTLSize::new(threads, 1, 1));
            };
        let pre = |name: &str, su: u64, em: u64, xin: (&BufferRef, u64), xh: (&BufferRef, u64)| {
            let b = [(a, su), (a, em), xin, xh, sc, plan[0], plan[1], plan[2]];
            run_ia(name, &b, ia_edn, 128);
        };
        pre("k_stq_moe_h128_pre_gu_w6", sp.su_gu, sp.em_g, x, pd);
        // ADR-0003 Wave 6D / 6K-1: `MOE_SMAT=1` uses contiguous tile-sorted `gu` (`w6.w = 1`) and fused
        // `k_stq_moe_act_pre_dn_w6` writing `xh_dn` into dead `s.proj` (zero new VRAM, zero scatter/gather).
        let (egu_mma, edn_mma) = s.w6d.moe_mma_names();
        if s.w6d.moe_smat {
            let proj = (&*s.proj, 0u64);
            let w6c_sorted = [abi.w6c[0], abi.w6c[1], abi.w6c[2], 1u32];
            let b_egu = [
                (a, sp.tr_gu),
                (a, sp.sv_gu),
                (a, sp.em_g),
                pd,
                sc,
                gu,
                plan[0],
                plan[1],
                plan[2],
            ];
            run_ia_w6c(egu_mma, &b_egu, ia_egu, abi.mma_threads, &w6c_sorted);
            let b_act = [(a, sp.su_dn), (a, sp.em_d), gu, proj, sc, plan[0], plan[2]];
            run_ia("k_stq_moe_act_pre_dn_w6", &b_act, ia_edn, 128);
            let b_edn = [
                (a, sp.tr_dn),
                (a, sp.sv_dn),
                (a, sp.em_d),
                proj,
                sc,
                pd,
                plan[0],
                plan[1],
                plan[2],
            ];
            run_ia(edn_mma, &b_edn, ia_edn, abi.mma_threads);
        } else {
            let mma = |name: &str, tr: u64, sv: u64, em: u64, xh, out| {
                let b = [
                    (a, tr),
                    (a, sv),
                    (a, em),
                    xh,
                    sc,
                    out,
                    plan[0],
                    plan[1],
                    plan[2],
                ];
                run_ia(
                    name,
                    &b,
                    if name.contains("egu") { ia_egu } else { ia_edn },
                    abi.mma_threads,
                );
            };
            mma(egu_mma, sp.tr_gu, sp.sv_gu, sp.em_g, pd, gu);
            {
                let nslots_u32 = nslots as u32;
                let e = self.b("k_stq_egu_act_pf");
                e.set_compute_pipeline_state(&self.k.ps["k_stq_egu_act_pf"]);
                e.set_buffer(0, Some(&s.gu), 0);
                e.set_buffer(1, Some(&s.pd), 0);
                e.set_bytes(2, 4, &nslots_u32 as *const u32 as *const _);
                e.dispatch_thread_groups(
                    MTLSize::new(mcfg.inter.div_ceil(256) as u64, nslots as u64, 1),
                    MTLSize::new(256, 1, 1),
                );
            }
            pre("k_stq_moe_h128_pre_dn_w6", sp.su_dn, sp.em_d, pd, gu);
            mma(edn_mma, sp.tr_dn, sp.sv_dn, sp.em_d, gu, pd);
        }
    }

    /// Wave 6A combine (replaces the baseline `k_moe_write` on the whole-chunk path): same bindings plus `eid` and
    /// `ne`; a slot with `eid >= ne` (dropped by the planner, so its `pd` row was never written) contributes zero
    /// and its `pd` row is never read. `pd` / `ew` / `eid` are row-0 based (the whole chunk, `r0 = 0`). Grid
    /// `(w6e_moe_write_grid_x(d, mt), mt)` x 256 threads.
    pub(super) fn w6_moe_write(&self, s: &Scr, ly: &Layer, mt: usize) {
        let mcfg = crate::model_cfg::global_cfg();
        let n = "k_moe_write_w6";
        let e = self.b(n);
        e.set_compute_pipeline_state(s.w6.pipe(n));
        let a: &BufferRef = &ly.a;
        bind_all(
            e,
            &[
                (&s.pd, 0),
                (&s.ew, 0),
                (a, ly.sgw),
                (&s.mixed, 0),
                (&s.inj, 0),
                (&s.h, 0),
                (&s.eid, 0),
            ],
        );
        let cfg = [ne() as u32, 0u32, 0u32, 0u32];
        e.set_bytes(7, 16, cfg.as_ptr() as *const _);
        // Wave 6E-2: column-major combine (one `part` read per column for all HC streams); one TG per token at M >= 64.
        let gx = crate::stq_kern::msl_wave6e::w6e_moe_write_grid_x(mcfg.d, mt);
        e.dispatch_thread_groups(
            MTLSize::new(gx as u64, mt as u64, 1),
            MTLSize::new(256, 1, 1),
        );
    }

    /// The unpack-once K6 GEMM pipeline: `k_stq_k6_gemm_f16_smem_w6` with `ERALLM_METAL_WAVE6_DENSE_SMEM=1`, else
    /// the Wave 2 `k_stq_k6_gemm_f16` (identical bindings, grid, and threads).
    pub(super) fn w6_k6_gemm<'s>(&'s self, s: &'s Scr) -> (&'static str, &'s ComputePipelineState) {
        if s.w6cfg.dense_smem {
            let n = "k_stq_k6_gemm_f16_smem_w6";
            (n, s.w6.pipe(n))
        } else {
            let n = "k_stq_k6_gemm_f16";
            (n, &self.k.ps[n])
        }
    }
}
