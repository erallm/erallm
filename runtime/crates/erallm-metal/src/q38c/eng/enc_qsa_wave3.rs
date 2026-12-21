//! ADR-0003 Metal Wave 3 host side: opt-in scratch (`W3QsaScr`), the Wave 3 pipeline binding (`Kern::bind_wave3`),
//! and the split-K GQA decode / 4-query tile-union prefill encoders. With both toggles unset nothing here allocates,
//! compiles, or dispatches, and every caller falls through to its unchanged baseline dispatch.

use super::enc_step_attn::AttnCx;
use super::*;
use crate::qsa::wave3::{self, W3Buf, Wave3QsaCfg, W3_MAX_SPLITS};
use crate::qsa::wave3_msl::{wave3_complete_library_src, WAVE3_KV_KERNELS};

/// Opt-in Wave 3 scratch: each buffer exists only when its toggle is set (`wave3::w3_buf_plan`).
#[derive(Default)]
pub struct W3QsaScr {
    /// `k_attn_step_qsa_gsk` partials (`ERALLM_METAL_QSA_DECODE_SPLIT=1`).
    pub split: Option<Buffer>,
    /// Tile-union pool ids / query masks / lengths (`ERALLM_METAL_QSA_PF_UNION=1`).
    pub u_pools: Option<Buffer>,
    pub u_mask: Option<Buffer>,
    pub u_cnt: Option<Buffer>,
}

impl W3QsaScr {
    pub fn new(dev: &Device, w3: &Wave3QsaCfg) -> W3QsaScr {
        let cfg = crate::model_cfg::global_cfg();
        let plan = wave3::w3_buf_plan(
            w3,
            cfg.qsa_qh,
            cfg.qsa_hd,
            crate::qsa::topk(),
            MMAX,
            crate::prefill::QSA_PF_SUB,
        );
        // Wave 6L-2 (`w3.w6h`): the plan sizes `Split` for the W6H partials + pre-scaled q rows.
        let get = |k: W3Buf| {
            plan.iter()
                .find(|(b, _)| *b == k)
                .map(|&(_, n)| zbuf(dev, n))
        };
        W3QsaScr {
            split: get(W3Buf::Split),
            u_pools: get(W3Buf::UPools),
            u_mask: get(W3Buf::UMask),
            u_cnt: get(W3Buf::UCnt),
        }
    }

    /// Step-transient buffers (residency set); empty with both toggles unset.
    pub fn bufs(&self) -> Vec<&Buffer> {
        [&self.split, &self.u_pools, &self.u_mask, &self.u_cnt]
            .into_iter()
            .flatten()
            .collect()
    }
}

impl Scr {
    /// Scratch for a session opened with the validated Wave 2 / Wave 3 / Wave 6A toggles (`wave2::open_cfg_w6` on
    /// the Metal open path, `wave2::DIAG_WAVES` for diagnostics). No toggle is reread from the process env here.
    pub fn with_waves(
        dev: &Device,
        w2cfg: crate::wave2::Wave2Cfg,
        w3cfg: Wave3QsaCfg,
        w6cfg: crate::wave2::Wave6aCfg,
    ) -> Scr {
        let mut s = Self::with_wave2_w6(dev, w2cfg, w6cfg);
        s.w3 = W3QsaScr::new(dev, &w3cfg);
        s.w3cfg = w3cfg;
        s
    }
}

impl Kern {
    /// Compile the Wave 3 library and bind the kernels `w3` enables (no-op with both toggles unset).
    /// Returns `Err` without mutating `self.ps` if compilation or PSO creation fails.
    pub fn try_bind_wave3(&mut self, dev: &Device, w3: &Wave3QsaCfg) -> Result<(), String> {
        if !w3.any() {
            return Ok(());
        }
        let kb = kvb_mtp();
        let mut names: Vec<&str> = Vec::new();
        if w3.decode_split {
            if !self.ps.contains_key("k_qsa_kvput") {
                return Err(format!(
                    "{}=1 reuses k_qsa_kvput: set Q38_QSA_G != 0",
                    wave3::ENV_QSA_DECODE_SPLIT
                ));
            }
            names.extend(["k_attn_step_qsa_gsk", "k_qsa_gsk_comb"]);
        }
        if w3.pf_union {
            names.extend(["k_qsa_pf_tile_union", "k_attn_pf_qsa_union"]);
        }
        // Wave 6L-2: `w3.w6h` comes from this open's `Wave6hCfg` (`wave3::open_w6h`), never a global.
        if w3.w6h {
            names.extend([
                "k_qsa_qprep_w6h",
                "k_attn_step_qsa_gsk_w6h",
                "k_qsa_gsk_comb_w6h",
            ]);
        }
        let opts = CompileOptions::new();
        opts.set_fast_math_enabled(false);
        let cfg = crate::model_cfg::global_cfg();
        let w6h_gsk_thr = if w3.w6h {
            let g = crate::qsa::attn_pf_qsa_g_for(cfg.qsa_qh, cfg.qsa_kvh);
            32 * crate::qsa::wave3_msl::w6h_gsk_shape(g).nsg as u64
        } else {
            0
        };
        let src = wave3_complete_library_src(cfg, crate::qsa::topk(), kb, w3.w6h);
        let lib = dev
            .new_library_with_source(&src, &opts)
            .map_err(|e| format!("Wave 3 MSL: {e}"))?;
        let mut built: Vec<(String, ComputePipelineState)> = Vec::new();
        for n in names {
            let need_th = match n {
                "k_qsa_qprep_w6h" | "k_qsa_gsk_comb_w6h" => 256,
                "k_attn_step_qsa_gsk_w6h" => w6h_gsk_thr,
                _ => 0,
            };
            let mut ns = vec![n.to_string()];
            if kb && (WAVE3_KV_KERNELS.contains(&n) || n == "k_attn_step_qsa_gsk_w6h") {
                ns.push(format!("{n}_kb"));
            }
            for k in ns {
                let f = lib
                    .get_function(&k, None)
                    .map_err(|e| format!("{k}: {e}"))?;
                let p = dev
                    .new_compute_pipeline_state_with_function(&f)
                    .map_err(|e| format!("{k}: {e}"))?;
                if need_th > 0 && p.max_total_threads_per_threadgroup() < need_th {
                    return Err(format!(
                        "{k}: max {} threads/TG < {need_th}",
                        p.max_total_threads_per_threadgroup()
                    ));
                }
                built.push((k, p));
            }
        }
        for (k, p) in built {
            self.ps.insert(k, p);
        }
        Ok(())
    }

    /// Compile the Wave 3 library and bind the kernels `w3` enables (no-op with both toggles unset).
    /// The decode split reuses the baseline `k_qsa_kvput` (compiled while `Q38_QSA_G != 0`).
    pub fn bind_wave3(&mut self, dev: &Device, w3: &Wave3QsaCfg) {
        self.try_bind_wave3(dev, w3)
            .unwrap_or_else(|e| panic!("{e}"));
    }
}

impl<'a> Enc<'a> {
    /// Wave 3 decode for a sparse single-stream step (per-token isel rows `t`, fused score or not): the same gate at
    /// every width `1..=MMAX`, so a token never switches attention kernels between M = 1 and M > 1 (R1-B1 + R3-m1).
    pub(super) fn w3_decode_sparse_on(&self, cx: &AttnCx) -> bool {
        wave3::decode_sparse_eligible(
            cx.s.w3cfg.decode_split,
            cx.ixw.is_some(),
            true,
            cx.st.m,
            MMAX,
        )
    }

    /// Wave 3 decode for a dense single-stream step of an indexed QSA layer (`cx.ixw.is_some()`, every token's
    /// position `< 4 (topk + 1) - 1`). Non-indexed layers (`Q38_QSA=0` or layers without an indexer) stay on
    /// baseline dense attention uniformly across all verify widths `1..=MMAX` (R2-B1 + R3-m1).
    pub(super) fn w3_decode_dense_on(&self, cx: &AttnCx) -> bool {
        wave3::decode_dense_eligible(
            cx.s.w3cfg.decode_split,
            cx.ixw.is_some(),
            true,
            cx.pos,
            cx.st.m,
            MMAX,
            crate::qsa::topk(),
        )
    }

    /// `k_qsa_kvput` (grid `(NKV, M)`) + `k_attn_step_qsa_gsk` (grid `(NQ / G, S, M)`) + `k_qsa_gsk_comb` (grid `(NQ, M)`)
    /// for the M tokens of one single-stream step; the isel rows (sparse tokens) are already selected.
    pub(super) fn w3_decode_attn(&self, cx: &AttnCx) {
        let mcfg = crate::model_cfg::global_cfg();
        let (qqh, qkvh, mt) = (mcfg.qsa_qh, mcfg.qsa_kvh, cx.st.m);
        let s = cx.s;
        let g = crate::qsa::attn_pf_qsa_g_for(qqh, qkvh);
        let (_, co, tt0, tkc, tvc, _, _) = cx.tok(0);
        // R1-B1: each token's S is a function of its own nk only (computed again in both kernels); the grid covers
        // the largest one, so M = 1 decode and M = 2..6 verify run the same splits for a token at the same position.
        let cap = wave3::qsa_decode_split_cap(qqh, g, W3_MAX_SPLITS);
        let sp =
            wave3::qsa_decode_grid_splits(cap, crate::qsa::topk(), (0..mt).map(|t| cx.tok(t).0));
        let split = s.w3.split.as_ref().expect("Wave 3 split scratch");
        if s.w3cfg.w6h {
            return self.w6h_qsa_decode(cx, split, g);
        }
        let mask = if self.ian.get() != 0 {
            mask_lo() as u32
        } else {
            64
        };
        let tb = [0u32, mt as u32, tt0, mask];
        let ctl: (&BufferRef, u64) = (&*s.ctl, co);
        let ab = [
            (&*s.proj, 0u64),
            (cx.a, cx.qn),
            (cx.a, cx.kn),
            (tkc, 0),
            (tvc, 0),
            (&*s.xo, 0),
            ctl,
        ];
        for (kn0, grid) in [
            ("k_qsa_kvput", MTLSize::new(qkvh as u64, mt as u64, 1)),
            (
                "k_attn_step_qsa_gsk",
                MTLSize::new((qqh / g) as u64, sp as u64, mt as u64),
            ),
        ] {
            let kq = akn(cx.ly.idx, kn0);
            let e = self.b(&kq);
            e.set_compute_pipeline_state(&self.k.ps[&kq]);
            for (i, (b, o)) in ab.iter().enumerate() {
                e.set_buffer(i as u64, Some(b), *o);
            }
            e.set_bytes(7, 16, tb.as_ptr() as *const _);
            e.set_buffer(8, Some(&s.isel), 0);
            e.set_buffer(9, Some(split), 0);
            e.dispatch_thread_groups(grid, MTLSize::new(256, 1, 1));
        }
        let e = self.b("k_qsa_gsk_comb");
        e.set_compute_pipeline_state(&self.k.ps["k_qsa_gsk_comb"]);
        for (i, (b, o)) in [(&*s.proj, 0u64), (split, 0), (&*s.xo, 0), ctl]
            .iter()
            .enumerate()
        {
            e.set_buffer(i as u64, Some(b), *o);
        }
        e.set_bytes(4, 16, tb.as_ptr() as *const _);
        e.dispatch_thread_groups(
            MTLSize::new(qqh as u64, mt as u64, 1),
            MTLSize::new(256, 1, 1),
        );
    }

    /// Wave 3 tile-union prefill of one QSA sub-batch `sub = (sub_off, sub_m, first sparse row t0)`: the dense rows
    /// `[0, t0)` through `k_attn_pf_qsa_g`, the sparse rows `[t0, sub_m)` through `k_qsa_pf_tile_union` +
    /// `k_attn_pf_qsa_union`. Returns false (nothing dispatched) when the toggle is off or the sub-batch is dense.
    pub(super) fn w3_pf_attn(
        &self,
        s: &Scr,
        ly: &Layer,
        pos: usize,
        mt: usize,
        sub: (usize, usize, Option<usize>),
        kqg: &str,
    ) -> bool {
        let (sub_off, sub_m, t0) = sub;
        let Some(t0) = t0.filter(|_| s.w3cfg.pf_union) else {
            return false;
        };
        let Mix::Attn { qn, kc, vc, .. } = &ly.mix else {
            unreachable!("w3_pf_attn: not an attention layer")
        };
        let mcfg = crate::model_cfg::global_cfg();
        let (qqh, qkvh) = (mcfg.qsa_qh, mcfg.qsa_kvh);
        let g_pf = crate::qsa::attn_pf_qsa_g_for(qqh, qkvh);
        if t0 > 0 {
            self.pf_qsa_g_rows(s, ly, pos, mt, (sub_off, t0), kqg);
        }
        let n_sp = sub_m - t0;
        let tiles = wave3::pf_union_tiles(n_sp) as u64;
        let (up, um, uc) = match (&s.w3.u_pools, &s.w3.u_mask, &s.w3.u_cnt) {
            (Some(a), Some(b), Some(c)) => (a, b, c),
            _ => panic!("Wave 3 union scratch"),
        };
        let e = self.b("k_qsa_pf_tile_union");
        e.set_compute_pipeline_state(&self.k.ps["k_qsa_pf_tile_union"]);
        for (i, b) in [&*s.isel, up, um, uc].into_iter().enumerate() {
            e.set_buffer(i as u64, Some(b), 0);
        }
        let cfg_u = [t0 as u32, n_sp as u32, 0u32, 0u32];
        e.set_bytes(4, 16, cfg_u.as_ptr() as *const _);
        e.dispatch_thread_groups(MTLSize::new(tiles, 1, 1), MTLSize::new(256, 1, 1));
        let ku = akn(ly.idx, "k_attn_pf_qsa_union");
        let e = self.b(&ku);
        e.set_compute_pipeline_state(&self.k.ps[&ku]);
        let a: &BufferRef = &ly.a;
        for (i, b, o) in [
            (0, &*s.proj, 0u64),
            (1, a, *qn),
            (3, kc, 0),
            (4, vc, 0),
            (5, &*s.xo, 0),
            (6, &*s.ctl, (4 * CTLW * pos) as u64),
        ] {
            e.set_buffer(i, Some(b), o);
        }
        let cfg_a = [sub_off as u32, mt as u32, t0 as u32, n_sp as u32];
        e.set_bytes(7, 16, cfg_a.as_ptr() as *const _);
        for (i, b) in [up, um, uc].into_iter().enumerate() {
            e.set_buffer(8 + i as u64, Some(b), 0);
        }
        e.dispatch_thread_groups(
            MTLSize::new(tiles, (qqh / g_pf) as u64, 1),
            MTLSize::new(128, 1, 1),
        );
        true
    }
}

impl<'a> Enc<'a> {
    /// Wave 6L-2 (`ERALLM_METAL_WAVE6_DECODE=1`) decode / verify attention: `k_qsa_kvput` (grid `(NKV, M)`) +
    /// `k_qsa_qprep_w6h` (grid `(M, NQ)`) + `k_attn_step_qsa_gsk_w6h` (grid `(M, NQ / G, S)`, `32 G` thr, token fastest)
    /// + `k_qsa_gsk_comb_w6h` (grid `(M, NQ)`); per-token `S` depends on `(w6h_qsa_split_cap, nk)` only.
    fn w6h_qsa_decode(&self, cx: &AttnCx, split: &Buffer, g: usize) {
        let mcfg = crate::model_cfg::global_cfg();
        let (qqh, qkvh, mt) = (mcfg.qsa_qh, mcfg.qsa_kvh, cx.st.m);
        let s = cx.s;
        let (_, co, tt0, tkc, tvc, _, _) = cx.tok(0);
        let cap = wave3::w6h_qsa_split_cap(0);
        let gthr = 32 * crate::qsa::wave3_msl::w6h_gsk_shape(g).nsg as u64;
        let sp =
            wave3::qsa_decode_grid_splits(cap, crate::qsa::topk(), (0..mt).map(|t| cx.tok(t).0));
        let tb = wave3::w6h_qsa_bt(mt, tt0, self.ian.get() != 0);
        let ctl: (&BufferRef, u64) = (&*s.ctl, co);
        let ab = [
            (&*s.proj, 0u64),
            (cx.a, cx.qn),
            (cx.a, cx.kn),
            (tkc, 0),
            (tvc, 0),
            (&*s.xo, 0),
            ctl,
        ];
        let m = mt as u64;
        for (kn0, grid, thr) in [
            ("k_qsa_kvput", MTLSize::new(qkvh as u64, m, 1), 256),
            ("k_qsa_qprep_w6h", MTLSize::new(m, qqh as u64, 1), 256),
            (
                "k_attn_step_qsa_gsk_w6h",
                MTLSize::new(m, (qqh / g) as u64, sp as u64),
                gthr,
            ),
        ] {
            let kq = if kn0 == "k_qsa_qprep_w6h" {
                kn0.to_string()
            } else {
                akn(cx.ly.idx, kn0)
            };
            let e = self.b(&kq);
            e.set_compute_pipeline_state(&self.k.ps[&kq]);
            for (i, (b, o)) in ab.iter().enumerate() {
                e.set_buffer(i as u64, Some(b), *o);
            }
            e.set_bytes(7, 16, tb.as_ptr() as *const _);
            e.set_buffer(8, Some(&s.isel), 0);
            e.set_buffer(9, Some(split), 0);
            e.dispatch_thread_groups(grid, MTLSize::new(thr, 1, 1));
        }
        let e = self.b("k_qsa_gsk_comb_w6h");
        e.set_compute_pipeline_state(&self.k.ps["k_qsa_gsk_comb_w6h"]);
        for (i, (b, o)) in [(&*s.proj, 0u64), (split, 0), (&*s.xo, 0), ctl]
            .iter()
            .enumerate()
        {
            e.set_buffer(i as u64, Some(b), *o);
        }
        e.set_bytes(4, 16, tb.as_ptr() as *const _);
        e.dispatch_thread_groups(MTLSize::new(m, qqh as u64, 1), MTLSize::new(256, 1, 1));
    }
}
