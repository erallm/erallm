//! ADR-0003 Metal Wave 6H host side (`ERALLM_METAL_WAVE6_DECODE=1`):
//! standalone `wave6h_decode.metal` pipeline compilation (`W6hScr`) and fail-fast dispatch methods
//! for fused K6 (`qkvz`, `qkvix`, `shgu+sact`), 2-stage zero-atomic `uint4` router, direct/fused MoE,
//! column-major `k_moe_write_w6h`, and unified `M = 1..6` scalar HC2 GEMV.
use super::*;
use crate::stq_kern::wave6h_cfg::{self, ENV_W6H_DECODE};

#[path = "enc_wave6h_l2.rs"]
mod l2;
use l2::{w6h_gdn_ab_fusable, w6h_mix_out_splitk_ok};

/// Compiled Wave 6H decode pipelines (allocated on `Scr::w6h` iff `ERALLM_METAL_WAVE6_DECODE=1`).
pub struct W6hScr {
    ps: HashMap<String, ComputePipelineState>,
    /// Wave 6L-2 `ERALLM_METAL_WAVE6_DECODE_MMA=1`: MMA8 K6 kernels for every `M = 1..6` (0-ULP across `M`).
    mma: bool,
}

impl W6hScr {
    /// Compile `wave6h_decode.metal` and materialize every pipeline, failing cleanly if any limit is exceeded.
    pub fn try_new(
        dev: &Device,
        cfg: &crate::model_cfg::ModelCfg,
        mma: bool,
    ) -> std::result::Result<Self, String> {
        let opts = CompileOptions::new();
        opts.set_fast_math_enabled(false);
        let src = wave6h_cfg::library(cfg);
        let lib = dev
            .new_library_with_source(&src, &opts)
            .map_err(|e| format!("Wave 6H MSL compile failed: {e}"))?;
        let mut ps = HashMap::new();
        for (name, need) in wave6h_cfg::kernel_specs() {
            let f = lib
                .get_function(&name, None)
                .map_err(|e| format!("Wave 6H function `{name}` missing: {e}"))?;
            let p = dev
                .new_compute_pipeline_state_with_function(&f)
                .map_err(|e| format!("Wave 6H pipeline `{name}` failed: {e}"))?;
            let max_tg = p.max_total_threads_per_threadgroup();
            if max_tg < need {
                return Err(format!(
                    "Wave 6H `{name}`: max_total_threads_per_threadgroup ({max_tg}) < {need}"
                ));
            }
            ps.insert(name, p);
        }
        Ok(Self { ps, mma })
    }

    /// `(kernel, threads)` of K6 `kind`: MMA8 under `ERALLM_METAL_WAVE6_DECODE_MMA=1`, else scalar `k_stq_k6_{tag}_w6h_m*`.
    fn k6(&self, kind: wave6h_cfg::K6Kind, tag: &str, mt: usize, thr: u64) -> (String, u64) {
        if self.mma {
            (
                wave6h_cfg::k6_mma_name(kind, mt),
                wave6h_cfg::k6_mma_threads(kind, mt),
            )
        } else {
            (format!("k_stq_k6_{tag}_w6h_m{mt}"), thr)
        }
    }

    /// Look up a compiled Wave 6H pipeline; panics instead of falling back if missing.
    pub fn pipe(&self, name: &str) -> &ComputePipelineState {
        self.ps.get(name).unwrap_or_else(|| {
            panic!("{ENV_W6H_DECODE}=1: pipeline `{name}` missing; refusing silent fallback")
        })
    }
}

impl<'a> Enc<'a> {
    fn w6h_scr<'s>(&self, s: &'s Scr) -> &'s W6hScr {
        s.w6h.as_ref().unwrap_or_else(|| {
            panic!("{ENV_W6H_DECODE}=1: W6hScr missing; refusing silent fallback")
        })
    }

    /// Unified `M = 1..6` low-register scalar HC2 GEMV (`k_hc2_{nd,mo}_a8_w6h_m{mt}`),
    /// 0-ULP bit-exact across `M = 1..6` and to baseline `k_hc2_{nd,mo}_a8_m1`.
    pub(super) fn w6h_hc(
        &self,
        s: &Scr,
        a: &BufferRef,
        w: &HcW,
        ctl: (&BufferRef, u64),
        masked: bool,
        mt: usize,
    ) {
        assert!(
            (1..=MMAX).contains(&mt) && w.cm,
            "{ENV_W6H_DECODE}=1: w6h_hc requires 1 <= mt <= {MMAX} and MMA8 weights (got mt={mt}, cm={})",
            w.cm
        );
        let w6h = self.w6h_scr(s);
        let cfg = crate::model_cfg::global_cfg();
        let mask_u32 = masked as u32;
        let nd_name = format!("k_hc2_nd_a8_w6h_m{mt}");
        {
            let e = self.b(&nd_name);
            e.set_compute_pipeline_state(w6h.pipe(&nd_name));
            for (i, (b, o)) in [
                (&*s.h, 0u64),
                (a, w.norm),
                (a, w.inj),
                (a, w.down.q),
                (a, w.down.sb),
                (&*s.n, 0),
                (&*s.blk, 0),
                (&*s.part, 0),
                ctl,
            ]
            .iter()
            .enumerate()
            {
                e.set_buffer(i as u64, Some(b), *o);
            }
            e.set_bytes(9, 4, &mask_u32 as *const u32 as *const _);
            e.dispatch_thread_groups(
                g1(wave6h_cfg::hc2_nd_tgs(cfg, mt)),
                MTLSize::new(wave6h_cfg::hc2_nd_threads(mt), 1, 1),
            );
        }
        let mo_name = format!("k_hc2_mo_a8_w6h_m{mt}");
        {
            let e = self.b(&mo_name);
            e.set_compute_pipeline_state(w6h.pipe(&mo_name));
            for (i, (b, o)) in [
                (&*s.part, 0u64),
                (a, w.up.q),
                (a, w.up.sb),
                (&*s.n, 0),
                (&*s.blk, 0),
                (&*s.mixed, 0),
                (&*s.inj, 0),
                ctl,
            ]
            .iter()
            .enumerate()
            {
                e.set_buffer(i as u64, Some(b), *o);
            }
            e.set_bytes(8, 4, &mask_u32 as *const u32 as *const _);
            e.dispatch_thread_groups(
                g1(wave6h_cfg::hc2_mo_tgs(cfg, mt)),
                MTLSize::new(wave6h_cfg::hc2_mo_threads(mt), 1, 1),
            );
        }
    }

    /// Masked fallback HC branch write (`k_stq_hc_write_w6h`) used when `w6h_mix_out_hc_write` falls back
    /// to `stq_dense` (e.g. masked `M = 4..6` verify or `sk == 1`), preserving inactive `s.h` rows via `w6h_live`.
    pub(super) fn w6h_hc_write(&self, s: &Scr, ctl: (&BufferRef, u64), masked: bool, mt: usize) {
        assert!((1..=MMAX).contains(&mt));
        let w6h = self.w6h_scr(s);
        let mcfg = crate::model_cfg::global_cfg();
        let e = self.b("k_stq_hc_write_w6h");
        e.set_compute_pipeline_state(w6h.pipe("k_stq_hc_write_w6h"));
        for (i, (b, o)) in [(&*s.h, 0u64), (&*s.stq_br, 0), (&*s.inj, 0), ctl]
            .iter()
            .enumerate()
        {
            e.set_buffer(i as u64, Some(b), *o);
        }
        let dims = [mt as u32, masked as u32, 0u32, 0u32];
        e.set_bytes(4, 16, dims.as_ptr() as *const _);
        e.dispatch_thread_groups(
            MTLSize::new(mcfg.d_h128() as u64, mt as u64, 1),
            MTLSize::new(128, 1, 1),
        );
    }

    /// Fused Split-K `gdn.out` / `attn.o` + `H128 * svh` + masked HC residual write directly into `s.h`
    /// (`k_stq_k6_sk_m{mt}`, or masked-aware MMA8 `k_stq_k6_sk_w6h_m{mt}` under `ERALLM_METAL_WAVE6_DECODE_MMA=1`,
    /// -> `k_stq_k6_red_hc_write_w6h`), eliminating `k_stq_hc_write` and `s.stq_br`.
    /// Returns `true` when both the projection and residual write completed.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn w6h_mix_out_hc_write(
        &self,
        s: &Scr,
        a: &BufferRef,
        m: &StqM,
        x_stride: usize,
        ctl: (&BufferRef, u64),
        masked: bool,
        mt: usize,
    ) -> bool {
        let mcfg = crate::model_cfg::global_cfg();
        let sk = if m.k % 128 == 0 && m.n % 128 == 0 && m.k > 0 && m.n > 0 {
            crate::stq_kern::k6_split_k(m.k, m.n)
        } else {
            0
        };
        let w6h = self.w6h_scr(s);
        if !w6h_mix_out_splitk_ok(
            m.rate_n,
            m.n,
            mcfg.d,
            sk,
            k6_gemv_on(),
            k6_splitk_on(),
            mt,
            w6h.mma || self.w4_k6_gemv_on(s, mt),
        ) {
            return false;
        }
        assert!(
            sk * mt * m.n * 4 <= s.stq_k6p.length() as usize,
            "{ENV_W6H_DECODE}=1: stq_k6p overflow for mix out S={sk} M={mt} N={}",
            m.n
        );
        let (it, ot, ntg) = ((m.k / 16) as u32, (m.n / 16) as u32, m.n / 128);
        {
            let (kn, thr) = match w6h.mma {
                true => w6h.k6(wave6h_cfg::K6Kind::Sk, "sk", mt, 0),
                false => (
                    crate::stq_kern::k6_sk_name(mt),
                    crate::stq_kern::k6_sk_threads(mt),
                ),
            };
            let e = self.b(&kn);
            e.set_compute_pipeline_state(if w6h.mma {
                w6h.pipe(&kn)
            } else {
                &self.k.ps[&kn]
            });
            e.set_buffer(0, Some(a), m.trellis);
            e.set_buffer(1, Some(&s.xo), 0);
            e.set_buffer(2, Some(a), m.suh);
            e.set_buffer(3, Some(&s.stq_k6p), 0);
            let dims = [it, ot, mt as u32, sk as u32];
            let opts = [(w6h.mma && masked) as u32, 0u32, x_stride as u32, 1u32];
            e.set_bytes(4, 16, dims.as_ptr() as *const _);
            e.set_bytes(5, 16, opts.as_ptr() as *const _);
            e.set_buffer(6, Some(ctl.0), ctl.1);
            e.dispatch_thread_groups(
                MTLSize::new(ntg as u64, sk as u64, 1),
                MTLSize::new(thr, 1, 1),
            );
        }
        {
            let e = self.b("k_stq_k6_red_hc_write_w6h");
            e.set_compute_pipeline_state(w6h.pipe("k_stq_k6_red_hc_write_w6h"));
            for (i, (b, o)) in [
                (&*s.stq_k6p, 0u64),
                (a, m.svh),
                (&*s.inj, 0),
                (&*s.h, 0),
                ctl,
            ]
            .iter()
            .enumerate()
            {
                e.set_buffer(i as u64, Some(b), *o);
            }
            let dims = [mt as u32, sk as u32, masked as u32, 0u32];
            e.set_bytes(5, 16, dims.as_ptr() as *const _);
            e.dispatch_thread_groups(
                MTLSize::new(ntg as u64, mt as u64, 1),
                MTLSize::new(128, 1, 1),
            );
        }
        true
    }

    /// Fused single-pass GDN `qkv + z (+ optional a8_g128 in_proj_{a,b})` K6 decode (`M = 1..6`, 1 dispatch).
    /// Returns `true` when `in_proj_{a,b}` was fused into this dispatch.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn w6h_gdn_qkvz(
        &self,
        s: &Scr,
        a: &BufferRef,
        sg: &StqMixGdn,
        ab: Option<&M>,
        ctl: (&BufferRef, u64),
        masked: bool,
        mt: usize,
    ) -> bool {
        assert!((1..=MMAX).contains(&mt));
        let w6h = self.w6h_scr(s);
        let mcfg = crate::model_cfg::global_cfg();
        let (gproj, gch, gvd) = (mcfg.gdn_proj(), mcfg.gdn_ch(), mcfg.gdn_vd());
        let n0 = sg.qkv.n / 128;
        let n1 = sg.z.n / 128;
        let (kn, thr) = w6h.k6(
            wave6h_cfg::K6Kind::Qkvz,
            "qkvz",
            mt,
            wave6h_cfg::k6_qkvz_threads(mt),
        );
        let nsg = (thr / 32) as usize;
        let ab_fused = ab.filter(|m| w6h_gdn_ab_fusable(m, mcfg));
        let (ab_n, ab_q, ab_sb, ab_tgs) = match ab_fused {
            Some(m) => {
                debug_assert_eq!(gch + gvd + m.n, gproj);
                (m.n, m.q, m.sb, m.n.div_ceil(nsg))
            }
            None => (0, sg.qkv.trellis, sg.qkv.trellis, 0),
        };
        let desc: [[u32; 4]; 2] = [
            [n0 as u32, 1u32, gproj as u32, 0],
            [n1 as u32, 1u32, gproj as u32, gch as u32],
        ];
        let cfg = [masked as u32, 2u32, ab_n as u32, (gch + gvd) as u32];
        let e = self.b(&kn);
        e.set_compute_pipeline_state(w6h.pipe(&kn));
        for (i, (b, o)) in [
            (a, sg.qkv.trellis),
            (a, sg.qkv.suh),
            (a, sg.qkv.svh),
            (a, sg.z.trellis),
            (a, sg.z.suh),
            (a, sg.z.svh),
            (&*s.mixed, 0u64),
            (&*s.proj, 0u64),
            ctl,
            (a, ab_q),
            (a, ab_sb),
        ]
        .iter()
        .enumerate()
        {
            e.set_buffer(i as u64, Some(b), *o);
        }
        e.set_bytes(11, 32, desc.as_ptr() as *const _);
        e.set_bytes(12, 16, cfg.as_ptr() as *const _);
        e.dispatch_thread_groups(g1(n0 + n1 + ab_tgs), MTLSize::new(thr, 1, 1));
        ab_fused.is_some()
    }

    /// Fused single-pass Attn `q + k + v (+ STQ ix_qk)` K6 decode (`M = 1..6`, 1 dispatch, zero `red_h128`).
    pub(super) fn w6h_attn_qkvix(
        &self,
        s: &Scr,
        a: &BufferRef,
        sa: &StqMixAttn,
        ix_stq: Option<StqM>,
        ctl: (&BufferRef, u64),
        masked: bool,
        mt: usize,
    ) {
        assert!((1..=MMAX).contains(&mt));
        let w6h = self.w6h_scr(s);
        let mcfg = crate::model_cfg::global_cfg();
        let (qastr, qq, qkv, ixd) = (
            mcfg.qsa_astr(),
            mcfg.qsa_qrows(),
            mcfg.qsa_kvrows(),
            mcfg.idx_qk_out(),
        );
        let (n0, n1, n2) = (sa.q.n / 128, sa.k.n / 128, sa.v.n / 128);
        let (n3, n_mats, m3) = match ix_stq {
            Some(sm) => (sm.n / 128, 4u32, sm),
            None => (0, 3u32, sa.v),
        };
        let desc: [[u32; 4]; 4] = [
            [n0 as u32, 1u32, qastr as u32, 0],
            [n1 as u32, 1u32, qastr as u32, qq as u32],
            [n2 as u32, 1u32, qastr as u32, (qq + qkv) as u32],
            [n3 as u32, 1u32 | (1u32 << 16), ixd as u32, 0],
        ];
        let cfg = [masked as u32, n_mats, 0u32, 0u32];
        let (kn, thr) = w6h.k6(
            wave6h_cfg::K6Kind::Qkvix,
            "qkvix",
            mt,
            wave6h_cfg::k6_qkvix_threads(mt),
        );
        let e = self.b(&kn);
        e.set_compute_pipeline_state(w6h.pipe(&kn));
        for (i, (b, o)) in [
            (a, sa.q.trellis),
            (a, sa.q.suh),
            (a, sa.q.svh),
            (a, sa.k.trellis),
            (a, sa.k.suh),
            (a, sa.k.svh),
            (a, sa.v.trellis),
            (a, sa.v.suh),
            (a, sa.v.svh),
            (a, m3.trellis),
            (a, m3.suh),
            (a, m3.svh),
            (&*s.mixed, 0u64),
            (&*s.proj, 0u64),
            (&*s.ixo, 0u64),
            ctl,
        ]
        .iter()
        .enumerate()
        {
            e.set_buffer(i as u64, Some(b), *o);
        }
        e.set_bytes(16, 64, desc.as_ptr() as *const _);
        e.set_bytes(17, 16, cfg.as_ptr() as *const _);
        e.dispatch_thread_groups(g1(n0 + n1 + n2 + n3), MTLSize::new(thr, 1, 1));
    }

    /// 2-stage zero-atomic `uint4` BF16 router + 8-SG parallel top-K + Split-K `sh.gate + sh.up -> s.stq_k6p`.
    /// Returns `true` when `s.stq_k6p` holds shared gate/up partials for fused `k_stq_k6_shdn_w6h_m{mt}`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn w6h_rtr_shgu(
        &self,
        s: &Scr,
        a: &BufferRef,
        r: &M,
        sh: Option<StqShx>,
        ctl: (&BufferRef, u64),
        masked: bool,
        mt: usize,
        layer_idx: usize,
    ) -> bool {
        assert!((1..=MMAX).contains(&mt));
        let w6h = self.w6h_scr(s);
        let mcfg = crate::model_cfg::global_cfg();
        let cfg_rtr = [
            rsh() as u32,
            masked as u32,
            mt as u32,
            mcfg.probit_sigma_bits(layer_idx),
        ];
        {
            let kn = format!("k_rtr_bf16_u4_w6h_m{mt}");
            let e = self.b(&kn);
            e.set_compute_pipeline_state(w6h.pipe(&kn));
            for (i, (b, o)) in [(a, r.q), (&*s.mixed, 0u64), (&*s.rs, 0), ctl]
                .iter()
                .enumerate()
            {
                e.set_buffer(i as u64, Some(b), *o);
            }
            e.set_bytes(4, 16, cfg_rtr.as_ptr() as *const _);
            e.dispatch_thread_groups(g1(mcfg.rtr_tgs()), MTLSize::new(256, 1, 1));
        }
        let Some(sh) = sh else {
            let e = self.b("k_rtr_topk_w6h");
            e.set_compute_pipeline_state(w6h.pipe("k_rtr_topk_w6h"));
            for (i, (b, o)) in [(&*s.rs, 0u64), (&*s.eid, 0), (&*s.ew, 0), ctl]
                .iter()
                .enumerate()
            {
                e.set_buffer(i as u64, Some(b), *o);
            }
            e.set_bytes(4, 16, cfg_rtr.as_ptr() as *const _);
            if mcfg.probit.is_some() {
                e.set_buffer(
                    5,
                    Some(&s.probit_stats),
                    crate::probit::stats_buf_offset(layer_idx, mcfg.nl),
                );
            }
            e.dispatch_thread_groups(g1(mt), MTLSize::new(256, 1, 1));
            return false;
        };
        let nblk = sh.gate.n / 128;
        let sk = wave6h_cfg::shgu_split_k(mcfg.d, mcfg.sh_inter);
        assert!(
            2 * mt * sk * mcfg.sh_inter * 4 <= s.stq_k6p.length() as usize,
            "{ENV_W6H_DECODE}=1: stq_k6p overflow for shgu sk={sk} mt={mt}"
        );
        {
            let (kn, thr) = w6h.k6(wave6h_cfg::K6Kind::ShguSk, "shgu_sk", mt, 256);
            let e = self.b(&kn);
            e.set_compute_pipeline_state(w6h.pipe(&kn));
            for (i, (b, o)) in [
                (a, sh.gate.trellis),
                (a, sh.gate.suh),
                (a, sh.up.trellis),
                (a, sh.up.suh),
                (&*s.mixed, 0u64),
                (&*s.stq_k6p, 0),
                ctl,
                (&*s.rs, 0),
                (&*s.eid, 0),
                (&*s.ew, 0),
            ]
            .iter()
            .enumerate()
            {
                e.set_buffer(i as u64, Some(b), *o);
            }
            let cfg_sk = [sk as u32, masked as u32, nblk as u32, 1u32];
            e.set_bytes(10, 16, cfg_sk.as_ptr() as *const _);
            e.set_bytes(11, 16, cfg_rtr.as_ptr() as *const _);
            if mcfg.probit.is_some() {
                e.set_buffer(
                    12,
                    Some(&s.probit_stats),
                    crate::probit::stats_buf_offset(layer_idx, mcfg.nl),
                );
            }
            e.dispatch_thread_groups(g1(mt + 2 * nblk * sk), MTLSize::new(thr, 1, 1));
        }
        true
    }

    /// Wave 6J-2 MoE decode (`M = 1..6`):
    /// - Direct unmasked `M = 1`: 8-way Split-K `(sk4, ks)` lean `k_stq_egu_gu_w6h_m1` (`128` thr) ->
    ///   fused lean `k_stq_edn_rag_w6h_m1` (`256` thr), skipping both planner and `k_stq_egu_act`.
    /// - Pair-grouped `M = 2..6` & masked steps: `k_stq_moe_plan_w6h` -> lean `SK = 8` `k_stq_egu_gu_w6h_rag`
    ///   -> fused lean `k_stq_edn_rag_w6h_rag` (deduplicates shared experts AND skips `k_stq_egu_act`).
    /// - Shared down: 4-way K-split `k_stq_k6_shdn_sk4_w6h_m{mt}` (`(D_H128, 4)` x `128` thr -> `s.stq_br`)
    ///   reduced directly inside column-major `16x256` `k_moe_write_w6h`.
    pub(super) fn w6h_moe_routed(
        &self,
        s: &Scr,
        ly: &Layer,
        sp: StqPe,
        ctl: (&BufferRef, u64),
        masked: bool,
        mt: usize,
        shgu_in_k6p: bool,
    ) {
        assert!((1..=MMAX).contains(&mt));
        let w6h = self.w6h_scr(s);
        let mcfg = crate::model_cfg::global_cfg();
        let (d, topk, sh_i, pds) = (mcfg.d, mcfg.topk, mcfg.sh_inter, mcfg.pd_slots());
        let a: &BufferRef = &ly.a;
        assert!(
            mt * topk * 2 * 8 * mcfg.inter * 4 <= s.gu.length() as usize,
            "{ENV_W6H_DECODE}=1: s.gu overflow for SK=8 mt={mt}"
        );
        let sk_sh = wave6h_cfg::shgu_split_k(mcfg.d, mcfg.sh_inter);
        let fuse_sh = if shgu_in_k6p { ly.stq_shx } else { None };
        let shdn_already_done = fuse_sh.map(|sh| {
            assert!(
                4 * mt * d * 4 <= s.stq_br.length() as usize,
                "{ENV_W6H_DECODE}=1: stq_br overflow for fused shdn_sk2 mt={mt}"
            );
            sh.down.svh
        });
        let (sh_tr, sh_su, sh_svg, sh_svu, cfg_sh) = match fuse_sh {
            Some(sh) => (
                sh.down.trellis,
                sh.down.suh,
                sh.gate.svh,
                sh.up.svh,
                [sk_sh as u32, 1u32, mt as u32, masked as u32],
            ),
            None => (sp.tr_dn, sp.su_dn, sp.sv_gu, sp.sv_gu, [0u32; 4]),
        };
        if mt == 1 && !masked {
            {
                let e = self.b("k_stq_egu_gu_w6h_m1");
                e.set_compute_pipeline_state(w6h.pipe("k_stq_egu_gu_w6h_m1"));
                let bufs = [
                    (a, sp.tr_gu),
                    (a, sp.su_gu),
                    (a, sp.em_g),
                    (&*s.mixed, 0u64),
                    (&*s.gu, 0),
                    (&*s.eid, 0),
                ];
                for (i, (b, o)) in bufs.iter().enumerate() {
                    e.set_buffer(i as u64, Some(b), *o);
                }
                e.dispatch_thread_groups(
                    MTLSize::new(mcfg.i_h128() as u64, topk as u64, 16),
                    MTLSize::new(128, 1, 1),
                );
            }
            {
                let gy = if fuse_sh.is_some() { topk + 2 } else { topk } as u64;
                let e = self.b("k_stq_edn_rag_w6h_m1");
                e.set_compute_pipeline_state(w6h.pipe("k_stq_edn_rag_w6h_m1"));
                let bufs = [
                    (a, sp.tr_dn),
                    (a, sp.su_dn),
                    (a, sp.sv_dn),
                    (a, sp.em_d),
                    (a, sp.sv_gu),
                    (a, sp.em_g),
                    (&*s.gu, 0u64),
                    (&*s.pd, 0),
                    (&*s.eid, 0),
                    (a, sh_tr),
                    (a, sh_su),
                    (&*s.stq_k6p, 0),
                    (a, sh_svg),
                    (a, sh_svu),
                    (&*s.stq_br, 0),
                ];
                for (i, (b, o)) in bufs.iter().enumerate() {
                    e.set_buffer(i as u64, Some(b), *o);
                }
                e.set_bytes(15, 16, cfg_sh.as_ptr() as *const _);
                e.dispatch_thread_groups(
                    MTLSize::new(mcfg.d_h128() as u64, gy, 1),
                    MTLSize::new(256, 1, 1),
                );
            }
        } else {
            {
                let e = self.b("k_stq_moe_plan_w6h");
                e.set_compute_pipeline_state(w6h.pipe("k_stq_moe_plan_w6h"));
                let bufs = [
                    (&*s.eid, 0u64),
                    ctl,
                    (&*s.stq_tasks, 0),
                    (&*s.stq_ia_egu, 0),
                    (&*s.stq_ia_edn, 0),
                    (&*s.stq_ntasks, 0),
                ];
                for (i, (b, o)) in bufs.iter().enumerate() {
                    e.set_buffer(i as u64, Some(b), *o);
                }
                let cfg = [
                    mt as u32,
                    masked as u32,
                    ne() as u32,
                    fuse_sh.is_some() as u32,
                ];
                e.set_bytes(6, 16, cfg.as_ptr() as *const _);
                e.dispatch_thread_groups(g1(1), MTLSize::new(mcfg.ne as u64, 1, 1));
            }
            {
                let e = self.b("k_stq_egu_gu_w6h_rag");
                e.set_compute_pipeline_state(w6h.pipe("k_stq_egu_gu_w6h_rag"));
                let bufs = [
                    (a, sp.tr_gu),
                    (a, sp.su_gu),
                    (a, sp.em_g),
                    (&*s.mixed, 0u64),
                    (&*s.gu, 0),
                    (&*s.stq_tasks, 0),
                    (&*s.stq_ntasks, 0),
                ];
                for (i, (b, o)) in bufs.iter().enumerate() {
                    e.set_buffer(i as u64, Some(b), *o);
                }
                e.dispatch_thread_groups_indirect(&s.stq_ia_egu, 0, MTLSize::new(128, 1, 1));
            }
            {
                let e = self.b("k_stq_edn_rag_w6h_rag");
                e.set_compute_pipeline_state(w6h.pipe("k_stq_edn_rag_w6h_rag"));
                let bufs = [
                    (a, sp.tr_dn),
                    (a, sp.su_dn),
                    (a, sp.sv_dn),
                    (a, sp.em_d),
                    (a, sp.sv_gu),
                    (a, sp.em_g),
                    (&*s.gu, 0u64),
                    (&*s.pd, 0),
                    (&*s.stq_tasks, 0),
                    (&*s.stq_ntasks, 0),
                    (a, sh_tr),
                    (a, sh_su),
                    (&*s.stq_k6p, 0),
                    (a, sh_svg),
                    (a, sh_svu),
                    (&*s.stq_br, 0),
                    ctl,
                ];
                for (i, (b, o)) in bufs.iter().enumerate() {
                    e.set_buffer(i as u64, Some(b), *o);
                }
                e.set_bytes(17, 16, cfg_sh.as_ptr() as *const _);
                e.dispatch_thread_groups_indirect(&s.stq_ia_edn, 0, MTLSize::new(256, 1, 1));
            }
        }
        if !shgu_in_k6p {
            let e = self.b("k_stq_sact");
            e.set_compute_pipeline_state(&self.k.ps["k_stq_sact"]);
            e.set_buffer(0, Some(&s.rs), (4 * ne()) as u64);
            e.set_buffer(1, Some(&s.sact), 0);
            let rs_st = rsh() as u32;
            e.set_bytes(2, 4, &rs_st as *const u32 as *const _);
            e.dispatch_thread_groups(
                MTLSize::new(mcfg.sact_tgs() as u64, mt as u64, 1),
                MTLSize::new(256, 1, 1),
            );
        }
        let (shdn_fused, sv_dn_off) = if let Some(sv_off) = shdn_already_done {
            (true, sv_off)
        } else if let Some(sh) = ly.stq_shx {
            if shgu_in_k6p {
                assert!(
                    4 * mt * d * 4 <= s.stq_br.length() as usize,
                    "{ENV_W6H_DECODE}=1: stq_br overflow for shdn_sk4 mt={mt}"
                );
                let sk = wave6h_cfg::shgu_split_k(mcfg.d, mcfg.sh_inter);
                let kn = format!("k_stq_k6_shdn_sk4_w6h_m{mt}");
                let e = self.b(&kn);
                e.set_compute_pipeline_state(w6h.pipe(&kn));
                for (i, (b, o)) in [
                    (a, sh.down.trellis),
                    (a, sh.down.suh),
                    (&*s.stq_k6p, 0u64),
                    (a, sh.gate.svh),
                    (a, sh.up.svh),
                    (&*s.stq_br, 0),
                    ctl,
                ]
                .iter()
                .enumerate()
                {
                    e.set_buffer(i as u64, Some(b), *o);
                }
                let cfg_sdn = [sk as u32, masked as u32, 0u32, 0u32];
                e.set_bytes(7, 16, cfg_sdn.as_ptr() as *const _);
                e.dispatch_thread_groups(
                    MTLSize::new(mcfg.d_h128() as u64, 2, 1),
                    MTLSize::new(256, 1, 1),
                );
                (true, sh.down.svh)
            } else {
                self.stq_dense(
                    s,
                    a,
                    &sh.down,
                    (&s.sact, 0),
                    sh_i,
                    false,
                    (&s.pd, 0),
                    pds * d,
                    topk * d,
                    mt,
                );
                (false, ly.sgw)
            }
        } else if !ly.sdn.fr && ly.sdn.bits == 8 && ly.sdn.gs == 128 {
            self.a8_g128(
                a,
                &ly.sdn,
                (&s.sact, 0),
                sh_i,
                (&s.pd, 0),
                pds * d,
                topk * d,
                ctl,
                mt,
            );
            (false, ly.sgw)
        } else {
            panic!(
                "{ENV_W6H_DECODE}=1: layer {} missing STQ/a8_g128 shared down",
                ly.idx
            );
        };
        {
            let e = self.b("k_moe_write_w6h");
            e.set_compute_pipeline_state(w6h.pipe("k_moe_write_w6h"));
            for (i, (b, o)) in [
                (&*s.pd, 0u64),
                (&*s.ew, 0),
                (a, ly.sgw),
                (&*s.mixed, 0),
                (&*s.inj, 0),
                (&*s.h, 0),
                (&*s.stq_br, 0),
                (a, sv_dn_off),
                ctl,
                (&*s.eid, 0),
            ]
            .iter()
            .enumerate()
            {
                e.set_buffer(i as u64, Some(b), *o);
            }
            let cfg_mw = [shdn_fused as u32, masked as u32, mt as u32, ne() as u32];
            e.set_bytes(10, 16, cfg_mw.as_ptr() as *const _);
            e.dispatch_thread_groups(
                MTLSize::new(mcfg.d_h128() as u64, mt as u64, 1),
                MTLSize::new(256, 1, 1),
            );
        }
    }
}
