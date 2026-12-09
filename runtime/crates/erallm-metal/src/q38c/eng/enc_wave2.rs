//! ADR-0003 Rank 1 Wave 2 opt-in prefill encoders: chained 256-row GDN sub-batches for wide chunks, the
//! unpack-once K6 dense GEMM, and the pre-prepared zero-barrier `half` MoE MMA. With every toggle at its default
//! and chunks `<= 256` rows, each helper here emits exactly the baseline dispatch sequence.

use super::*;
use crate::wave2::{self, CsRef};

/// Opt-in Wave 2 scratch. Each buffer exists only when its toggle (or a `> 256`-row chunk) needs it, so with every
/// toggle unset and chunks `<= 256` rows the session allocates zero extra buffers (`wave2::w2_buf_plan` is empty).
pub struct W2Scr {
    /// Unpack-once K6 (`ERALLM_METAL_PREFILL_UNPACK_K6=1`): FP16 weights `[n_cols][K]` + per-row FP32 input scales.
    pub k6: Option<W2Pair>,
    /// Half MoE (`ERALLM_METAL_PREFILL_MOE_HALF=1`): sorted FP16 inputs (gate/up `[2][rows][D]` aliased with down
    /// `[rows][I]`) + per-row FP32 scales (`[2][rows]`).
    pub moe: Option<W2Pair>,
    /// Temp conv windows chaining the 256-row GDN sub-batches of a wider chunk (`alloc_m > 256`).
    pub gdn_cs: Option<[Buffer; 2]>,
}

/// FP16 data buffer + its per-row FP32 scale buffer.
pub struct W2Pair {
    pub data: Buffer,
    pub sc: Buffer,
}

impl W2Scr {
    pub fn new(dev: &Device, alloc_m: usize, w2: &wave2::Wave2Cfg) -> W2Scr {
        Self::new_with_mscr(dev, alloc_m, mscr(), w2)
    }

    pub fn new_with_mscr(
        dev: &Device,
        alloc_m: usize,
        mscr_rows: usize,
        w2: &wave2::Wave2Cfg,
    ) -> W2Scr {
        let cfg = crate::model_cfg::global_cfg();
        let plan = wave2::w2_buf_plan(cfg, w2, stq_on(), alloc_m, mscr_rows)
            .unwrap_or_else(|e| panic!("W2Scr: {e}"));
        let get = |k: wave2::W2Buf| {
            plan.iter()
                .find(|(b, _)| *b == k)
                .map(|&(_, bytes)| zbuf(dev, bytes))
        };
        let pair = |d: wave2::W2Buf, s: wave2::W2Buf| {
            get(d).map(|data| W2Pair {
                data,
                sc: get(s).expect("W2Scr: scale buffer planned with its data buffer"),
            })
        };
        W2Scr {
            k6: pair(wave2::W2Buf::K6W, wave2::W2Buf::K6Sc),
            moe: pair(wave2::W2Buf::MoeXh, wave2::W2Buf::MoeSc),
            gdn_cs: get(wave2::W2Buf::GdnCs0).map(|c0| {
                [
                    c0,
                    get(wave2::W2Buf::GdnCs1).expect("W2Scr: GDN windows come in pairs"),
                ]
            }),
        }
    }

    /// Step-transient buffers (memory report / residency set); empty with every toggle unset.
    pub fn bufs(&self) -> Vec<&Buffer> {
        let mut v = Vec::new();
        for p in [&self.k6, &self.moe].into_iter().flatten() {
            v.push(&p.data);
            v.push(&p.sc);
        }
        v.extend(self.gdn_cs.iter().flatten());
        v
    }
}

impl Scr {
    /// Plan the prefill of `[start, end)` with this session's allocated rows and validated tail merge.
    pub fn plan_prefill(
        &self,
        start: usize,
        end: usize,
        chunk_m: usize,
    ) -> crate::prefill::PrefillPlan {
        crate::prefill::plan_prefill(
            start,
            end,
            chunk_m,
            self.prefill_rows,
            self.w2cfg.tail_merge_max,
        )
    }
}

/// Bind `bufs` at buffer slots `0..bufs.len()`.
fn bind_all(e: &ComputeCommandEncoderRef, bufs: &[(&BufferRef, u64)]) {
    for (i, (b, o)) in bufs.iter().enumerate() {
        e.set_buffer(i as u64, Some(b), *o);
    }
}

impl<'a> Enc<'a> {
    /// Batched-prefill tail (gate with [`crate::prefill::prefill_tail_needed`]) shared by production
    /// `prefill_batched_range` and `Model::pfprof_prod`: GDN conv-window parity sync for every layer, then the
    /// final hidden-row copy `s.h[last_mc - 1] -> s.h[0]`.
    pub fn prefill_tail(
        &self,
        s: &Scr,
        layers: &[Layer],
        gdn_sync: Option<(usize, usize)>,
        last_mc: usize,
    ) {
        if let Some((src_cs, dst_cs)) = gdn_sync {
            for ly in layers {
                self.sync_gdn_conv(ly, src_cs, dst_cs);
            }
        }
        if last_mc > 1 {
            self.copy_h_row_to_0(s, last_mc - 1);
        }
    }

    /// GDN FP32 prefill recurrence for one chunk. Chunks wider than the kernel's 256-row cap run as chained
    /// sub-batches: sub 0 reads `cs[in_cs]`, the last writes `cs[out_cs]`, and `s.w2.gdn_cs` carries the window.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prefill_gdn_rec(
        &self,
        s: &Scr,
        a: &BufferRef,
        (cw, al, dt): (u64, u64, u64),
        sf: &BufferRef,
        cs: &[Buffer; 6],
        (in_cs, out_cs): (usize, usize),
        mt: usize,
        pf_on: bool,
    ) {
        let mcfg = crate::model_cfg::global_cfg();
        let (gproj, gvd, gvh, gvd_h) = (
            mcfg.gdn_proj(),
            mcfg.gdn_vd(),
            mcfg.gdn_vh,
            mcfg.gdn_vd_head,
        );
        let (gdn_k, sub) = if pf_on {
            ("k_gdn_prefill_pf_fp32_r4", wave2::PF_SUB_M)
        } else {
            ("k_gdn_prefill_m32_fp32_r4", 32)
        };
        let subs = wave2::sub_batches(mt, sub);
        let plan = wave2::gdn_sub_plan(subs.len(), in_cs, out_cs);
        let tmp = s.w2.gdn_cs.as_ref();
        if subs.len() > 1 {
            assert!(
                tmp.is_some_and(|t| t.iter().all(|b| b.length() >= cs[in_cs].length())),
                "prefill_gdn_rec: mt={mt} > {sub} needs Wave 2 GDN temp windows (alloc rows > {sub})"
            );
        }
        let pick = |c: CsRef| -> &BufferRef {
            match c {
                CsRef::Layer(i) => &cs[i],
                CsRef::Tmp(j) => &tmp.expect("checked above")[j],
            }
        };
        for (&(r0, sm), &(ci, co)) in subs.iter().zip(&plan) {
            let e = self.b(gdn_k);
            e.set_compute_pipeline_state(&self.k.ps[gdn_k]);
            bind_all(
                e,
                &[
                    (&*s.proj, (4 * gproj * r0) as u64),
                    (a, cw),
                    (a, al),
                    (a, dt),
                    (pick(ci), 0),
                    (pick(co), 0),
                    (sf, 0),
                    (&*s.y, (4 * gvd * r0) as u64),
                ],
            );
            let mc_u32 = sm as u32;
            e.set_bytes(8, 4, &mc_u32 as *const u32 as *const _);
            e.dispatch_thread_groups(g1(gvh * gvd_h / 16), MTLSize::new(128, 1, 1));
        }
    }

    /// Unpack-once K6 dense GEMM (`ERALLM_METAL_PREFILL_UNPACK_K6=1`, `M >= 256`). Returns `Ok(false)` without
    /// encoding anything when ineligible (the caller picks the baseline path via `wave2::k6_pf_route`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn w2_k6_dense(
        &self,
        s: &Scr,
        a: &BufferRef,
        m: &StqM,
        x: (&BufferRef, u64),
        (x_stride, x_ksliced): (usize, bool),
        y: (&BufferRef, u64),
        (y_stride, y_col_off): (usize, usize),
        mt: usize,
    ) -> Result<bool, String> {
        const KN: [&str; 3] = [
            "k_stq_k6_h128_pre",
            "k_stq_k6_unpack_f16",
            "k_stq_k6_gemm_f16",
        ];
        // ADR-0003 Wave 6A R1: with `ERALLM_METAL_WAVE6_DENSE_SMEM=1` an in-scope chunk whose prerequisite is unmet
        // is an `Err` naming it (`wave2::k6_dense_gate`) instead of silently running the unstaged baseline MMA.
        if !s.w2cfg.unpack_k6 {
            return Ok(false);
        }
        let k6 = s.w2.k6.as_ref();
        let w_bytes = k6.map_or(0, |p| p.data.length() as usize);
        let rows = mt.div_ceil(wave2::K6_GEMM_MTILE) * wave2::K6_GEMM_MTILE;
        let xp_need = rows.checked_mul(m.k).and_then(|v| v.checked_mul(2));
        let sc_len = k6.map_or(0, |p| p.sc.length() as usize);
        let w6_pipe = "k_stq_k6_gemm_f16_smem_w6";
        let unmet = if k6.is_none() {
            Some("W2Scr::k6 unpack-once K6 scratch not allocated".to_string())
        } else if wave2::k6_unpack_cols(m.k, m.n, w_bytes).is_none() {
            Some(format!(
                "K6 weight scratch {w_bytes} B < one 128-col tile (K={})",
                m.k
            ))
        } else if !xp_need.is_some_and(|need| need <= s.stq_xp.length() as usize) {
            Some(format!(
                "stq_xp capacity {} B < {rows} x {} FP16",
                s.stq_xp.length(),
                m.k
            ))
        } else if rows * 4 > sc_len {
            Some(format!("K6 scale scratch {sc_len} B < {rows} rows"))
        } else if let Some(n) = KN.iter().find(|n| !self.k.ps.contains_key(**n)) {
            Some(format!("pipeline {n} missing"))
        } else if s.w6cfg.dense_smem && !s.w6.has(w6_pipe) {
            Some(format!("pipeline {w6_pipe} missing"))
        } else {
            None
        };
        let pf = self.use_pf(mt);
        match wave2::k6_dense_gate(s.w2cfg.unpack_k6, pf, mt, s.w6cfg.dense_smem, unmet) {
            Ok(true) => {}
            Ok(false) => return Ok(false),
            Err(e) => return Err(format!("ADR-0003 Wave 6A: {e}")),
        }
        let (k6w, k6sc) = k6.map(|p| (&*p.data, &*p.sc)).expect("k6_dense_gate");
        let nc = wave2::k6_unpack_cols(m.k, m.n, w_bytes).expect("eligible");
        let (it, ot) = ((m.k / 16) as u32, (m.n / 16) as u32);
        {
            let e = self.b(KN[0]);
            e.set_compute_pipeline_state(&self.k.ps[KN[0]]);
            bind_all(e, &[x, (a, m.suh), (&*s.stq_xp, 0), (k6sc, 0)]);
            let cfg = [m.k as u32, mt as u32, x_stride as u32, x_ksliced as u32];
            e.set_bytes(4, 16, cfg.as_ptr() as *const _);
            e.dispatch_thread_groups(g1(mt), MTLSize::new(256, 1, 1));
        }
        for n0 in (0..m.n).step_by(nc) {
            let ncols = (m.n - n0).min(nc);
            {
                let e = self.b(KN[1]);
                e.set_compute_pipeline_state(&self.k.ps[KN[1]]);
                bind_all(e, &[(a, m.trellis), (k6w, 0)]);
                let dims = [it, ot, (n0 / 16) as u32, (ncols / 16) as u32];
                e.set_bytes(2, 16, dims.as_ptr() as *const _);
                e.dispatch_thread_groups(
                    MTLSize::new((ncols / 128) as u64, it as u64, 1),
                    MTLSize::new(256, 1, 1),
                );
            }
            // ADR-0003 Wave 6A: `ERALLM_METAL_WAVE6_DENSE_SMEM=1` swaps in the TG-staged GEMM (same ABI).
            let (gemm, gemm_ps) = self.w6_k6_gemm(s);
            let e = self.b(gemm);
            e.set_compute_pipeline_state(gemm_ps);
            bind_all(e, &[(k6w, 0), (&*s.stq_xp, 0), (k6sc, 0), (a, m.svh), y]);
            let dims = [m.k as u32, mt as u32, y_stride as u32, ncols as u32];
            let opts = [(y_col_off + n0) as u32, n0 as u32, 0u32, 0u32];
            e.set_bytes(5, 16, dims.as_ptr() as *const _);
            e.set_bytes(6, 16, opts.as_ptr() as *const _);
            e.dispatch_thread_groups(
                MTLSize::new(
                    (ncols / 128) as u64,
                    mt.div_ceil(wave2::K6_GEMM_MTILE) as u64,
                    1,
                ),
                MTLSize::new(256, 1, 1),
            );
        }
        Ok(true)
    }

    /// Whether the pre-prepared `half` MoE path is enabled, allocated, and compiled (`..._MOE_HALF=1`).
    pub(super) fn w2_moe_ready(&self, s: &Scr) -> bool {
        let mcfg = crate::model_cfg::global_cfg();
        s.w2cfg.moe_half
            && s.w2.moe.as_ref().is_some_and(|p| {
                wave2::moe_xh_bytes(mcfg.d, mcfg.inter, mcfg.topk)
                    .is_some_and(|b| b <= p.data.length() as usize)
            })
            && crate::stq_kern::WAVE2_KERNELS[..4]
                .iter()
                .all(|n| self.k.ps.contains_key(*n))
    }

    /// Pre-prepared zero-barrier `half` routed MoE for one `<= 256`-row sub-batch whose `k_stq_moe_plan_pf` already
    /// ran: sorted FP16 gate/up rows -> `k_stq_egu_mma_h` -> SwiGLU -> sorted FP16 down rows -> `k_stq_edn_mma_h`.
    pub(super) fn w2_moe_routed(
        &self,
        s: &Scr,
        a: &BufferRef,
        sp: &StqPe,
        x: (&BufferRef, u64),
        mt: usize,
    ) {
        let mcfg = crate::model_cfg::global_cfg();
        let plan: [(&BufferRef, u64); 3] =
            [(&s.stq_tasks, 0), (&s.stq_slots, 0), (&s.stq_ntasks, 0)];
        let moe =
            s.w2.moe
                .as_ref()
                .expect("w2_moe_routed: requires w2_moe_ready");
        let (xh, sc) = ((&*moe.data, 0u64), (&*moe.sc, 0u64));
        let run_ia = |name: &str, bufs: &[(&BufferRef, u64)], ia: &BufferRef| {
            let e = self.b(name);
            e.set_compute_pipeline_state(&self.k.ps[name]);
            bind_all(e, bufs);
            e.dispatch_thread_groups_indirect(ia, 0, MTLSize::new(128, 1, 1));
        };
        let pre = |name: &str, su: u64, em: u64, xin: (&BufferRef, u64)| {
            let b = [(a, su), (a, em), xin, xh, sc, plan[0], plan[1], plan[2]];
            run_ia(name, &b, &s.stq_ia_edn);
        };
        pre("k_stq_moe_h128_pre_gu", sp.su_gu, sp.em_g, x);
        run_ia(
            "k_stq_egu_mma_h",
            &[
                (a, sp.tr_gu),
                (a, sp.sv_gu),
                (a, sp.em_g),
                xh,
                sc,
                (&s.gu, 0),
                plan[0],
                plan[1],
                plan[2],
            ],
            &s.stq_ia_egu,
        );
        {
            let nslots = mt * mcfg.topk;
            let nslots_u32 = nslots as u32;
            let e = self.b("k_stq_egu_act_pf");
            e.set_compute_pipeline_state(&self.k.ps["k_stq_egu_act_pf"]);
            e.set_buffer(0, Some(&s.gu), 0);
            e.set_buffer(1, Some(&s.act), 0);
            e.set_bytes(2, 4, &nslots_u32 as *const u32 as *const _);
            e.dispatch_thread_groups(
                MTLSize::new(mcfg.inter.div_ceil(256) as u64, nslots as u64, 1),
                MTLSize::new(256, 1, 1),
            );
        }
        pre("k_stq_moe_h128_pre_dn", sp.su_dn, sp.em_d, (&s.act, 0));
        run_ia(
            "k_stq_edn_mma_h",
            &[
                (a, sp.tr_dn),
                (a, sp.sv_dn),
                (a, sp.em_d),
                xh,
                sc,
                (&s.pd, 0),
                plan[0],
                plan[1],
                plan[2],
            ],
            &s.stq_ia_edn,
        );
    }
}
