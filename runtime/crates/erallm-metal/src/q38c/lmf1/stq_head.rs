use super::*;
use std::collections::HashMap;

/// STQ-K6 FRT1-g128 draft pre-filter state (M=1 draft only -> top-128 or Wave 6K-2 top-32 OBC -> exact STQ rescore).
struct StqFrt1Draft {
    fast_draft: bool,
    ps: HashMap<String, ComputePipelineState>,
    p4: Buffer,
    s: Buffer,
    sgn: Buffer,
    xh: Buffer,
    scores: Buffer,
    mm: Buffer,
    meta: Buffer,
    hist: Buffer,
    cnt: Buffer,
    cut: Buffer,
    cand: Buffer,
    uniq_blks: Buffer,
    ia_rescore: Buffer,
    n_blks: Buffer,
    blk_logits: Buffer,
    tgv: Buffer,
    tgr: Buffer,
    oval: Buffer,
}

/// Metal Wave 6B (`ERALLM_METAL_WAVE6_LM_ARGMAX=1`): fused `k_stq_k6_lm_argmax_m{1..6}` + `k_stq_lm_argmax_reduce`.
struct StqLmArgmax {
    /// `gemv[m - 1]` = `k_stq_k6_lm_argmax_m{m}`.
    gemv: Vec<ComputePipelineState>,
    reduce: ComputePipelineState,
    /// `LM_ARGMAX_M_MAX * (V / 128)` `(max bits, idx)` pairs.
    part: Buffer,
    n_blks: usize,
}

/// Fail-fast shape check + `lmh_argmax` library build (`None` when off: nothing compiled).
fn build_lm_argmax(
    dev: &Device,
    d: usize,
    v: usize,
    rate_n: usize,
    on: bool,
) -> Option<StqLmArgmax> {
    if !on {
        return None;
    }
    super::validate_lm_argmax_shape(d, v, rate_n).unwrap_or_else(|e| panic!("{e}"));
    let opts = CompileOptions::new();
    opts.set_fast_math_enabled(false);
    let lib = dev
        .new_library_with_source(
            &super::lmh_argmax_msl_for(crate::model_cfg::global_cfg()),
            &opts,
        )
        .unwrap_or_else(|e| panic!("Wave 6B lm argmax MSL: {e}"));
    let pso = |n: &str, th: u64| {
        let f = lib
            .get_function(n, None)
            .unwrap_or_else(|e| panic!("{n}: {e}"));
        let p = dev
            .new_compute_pipeline_state_with_function(&f)
            .unwrap_or_else(|e| panic!("{n}: {e}"));
        assert!(
            p.max_total_threads_per_threadgroup() >= th,
            "{n}: max {} threads/TG < {th}",
            p.max_total_threads_per_threadgroup()
        );
        p
    };
    let n_blks = v / 128;
    Some(StqLmArgmax {
        gemv: (1..=super::LM_ARGMAX_M_MAX)
            .map(|m| pso(&super::lm_argmax_kernel_name(m), super::LM_ARGMAX_THREADS))
            .collect(),
        reduce: pso(super::LM_ARGMAX_REDUCE, super::LM_ARGMAX_REDUCE_THREADS),
        part: dev.new_buffer(
            super::lm_argmax_partial_bytes(v) as u64,
            MTLResourceOptions::StorageModeShared,
        ),
        n_blks,
    })
}

use erallm_assets::frt1::{
    chk_stq_lm, decode_s1v1_header, encode_s1v1_header, FRT1_HEADER_V1_BYTES,
};

fn build_stq_frt1(lm_buf: &Buffer, sm: &crate::eng::StqM) -> (Vec<u32>, Vec<u16>) {
    use rayon::prelude::*;
    let (d, v) = (sm.k, sm.n);
    let g128 = d / 128;
    let it = d / 16;
    let ot = v / 16;
    assert!(
        d % 128 == 0 && v % 128 == 0 && sm.rate_n == 96,
        "build_stq_frt1: d={d} v={v} rate_n={}",
        sm.rate_n
    );
    let base_ptr = lm_buf.contents() as *const u8;
    let tr = unsafe {
        std::slice::from_raw_parts(
            base_ptr.add(sm.trellis as usize) as *const u16,
            it * ot * 96,
        )
    };
    let suh = unsafe { std::slice::from_raw_parts(base_ptr.add(sm.suh as usize) as *const u16, d) };
    let svh = unsafe { std::slice::from_raw_parts(base_ptr.add(sm.svh as usize) as *const u16, v) };
    let sg = sign128();
    let nblks = v / 128;
    let mut p4 = vec![0u32; g128 * v * 4];
    let mut sc = vec![0u16; g128 * v];
    let (pp, sp) = (p4.as_mut_ptr() as usize, sc.as_mut_ptr() as usize);
    (0..nblks).into_par_iter().for_each(|blk| {
        let mut tr_blk = vec![0u16; it * 8 * 96];
        for i in 0..it {
            let src0 = (i * ot + blk * 8) * 96;
            tr_blk[i * 8 * 96..(i + 1) * 8 * 96].copy_from_slice(&tr[src0..src0 + 8 * 96]);
        }
        let w =
            crate::stq::dense_decode_f32(&tr_blk, suh, &svh[blk * 128..(blk + 1) * 128], it, 8, 96);
        let mut b = [0f32; 128];
        for o in 0..128 {
            let r = blk * 128 + o;
            for g in 0..g128 {
                for j in 0..128 {
                    b[j] = w[(g * 128 + j) * 128 + o] * sg[j];
                }
                fwht128(&mut b);
                let (mut a, mut ww) = (0f32, [0u32; 4]);
                for j in 0..128 {
                    a += b[j].abs();
                    if b[j] >= 0.0 {
                        ww[j >> 5] |= 1 << (j & 31);
                    }
                }
                let h = crate::frt::f2h(a / 128.0);
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        ww.as_ptr(),
                        (pp as *mut u32).add((g * v + r) * 4),
                        4,
                    );
                    *(sp as *mut u16).add(g * v + r) = h;
                }
            }
        }
    });
    (p4, sc)
}

/// Exact STQ-K6 `lm_head`: verify `M = w` runs exact `k_stq_k6_mma_m{1,3,6,32}`; `M = 1` draft uses FRT1-g128 top-128 +
/// `k_stq_lm_dedup_blocks` + `k_stq_lm_draft_rescore` when `Q38_STQ_LM_DRAFT != 0`.
pub struct StqLmHead {
    lm_buf: Buffer,
    sm: crate::eng::StqM,
    d: usize,
    v: usize,
    g128: usize,
    ntg_scan: usize,
    ntg_hist: usize,
    ps: HashMap<String, ComputePipelineState>,
    xp: Buffer,
    logits: Buffer,
    frt1: Option<StqFrt1Draft>,
    lm_argmax: Option<StqLmArgmax>,
    last_draft: std::cell::Cell<bool>,
}

impl StqLmHead {
    pub fn new(
        dev: &Device,
        lm_buf: &Buffer,
        sm: crate::eng::StqM,
        k: &crate::eng::Kern,
        checkpoint_dir: &std::path::Path,
    ) -> StqLmHead {
        let on = super::lm_argmax_from_env(&|n| std::env::var(n)).unwrap_or_else(|e| panic!("{e}"));
        Self::new_with_lm_argmax(dev, lm_buf, sm, k, checkpoint_dir, on)
    }

    pub fn new_with_lm_argmax(
        dev: &Device,
        lm_buf: &Buffer,
        sm: crate::eng::StqM,
        k: &crate::eng::Kern,
        checkpoint_dir: &std::path::Path,
        lm_argmax_on: bool,
    ) -> StqLmHead {
        let opt = MTLResourceOptions::StorageModeShared;
        let nb = |n: usize| dev.new_buffer((n.max(4) * 4) as u64, opt);
        let (d, v) = (sm.k, sm.n);
        let g128 = d / 128;
        let ntg_scan = v / 256;
        let ntg_hist = (v + 1023) / 1024;
        let stq_names = [
            "k_stq_h128_pre",
            "k_stq_k6_mma_m1",
            "k_stq_k6_mma_m3",
            "k_stq_k6_mma_m6",
            "k_stq_k6_mma_m32",
            "k_stq_argmax_m",
            "k_stq_lm_dedup_blocks",
            "k_stq_lm_draft_rescore",
            "k_stq_lm_argmax_blocks",
            "k_stq_lm_phat_blocks",
            "k_stq_lm_phat_dense",
        ];
        let ps: HashMap<String, ComputePipelineState> = stq_names
            .iter()
            .map(|&n| (n.to_string(), k.pso(n).clone()))
            .collect();
        let draft_on = std::env::var("Q38_STQ_LM_DRAFT")
            .map(|v| v != "0")
            .unwrap_or(true);
        let frt1 = if draft_on {
            let t0 = std::time::Instant::now();
            let base_ptr = lm_buf.contents() as *const u8;
            let tr = unsafe {
                std::slice::from_raw_parts(
                    base_ptr.add(sm.trellis as usize) as *const u16,
                    (d / 16) * (v / 16) * sm.rate_n,
                )
            };
            let suh = unsafe {
                std::slice::from_raw_parts(base_ptr.add(sm.suh as usize) as *const u16, d)
            };
            let svh = unsafe {
                std::slice::from_raw_parts(base_ptr.add(sm.svh as usize) as *const u16, v)
            };
            let h = chk_stq_lm(tr, suh, svh);
            let (np, ns) = (g128 * v * 16, g128 * v * 2);
            let path = std::env::var("Q38_STQ_FRT1_CACHE")
                .map(std::path::PathBuf::from)
                .unwrap_or_else(|_| checkpoint_dir.join("stq_lmh_frt1.bin"));
            let hdr = |b: &[u8]| {
                b.len() == FRT1_HEADER_V1_BYTES + np + ns
                    && decode_s1v1_header(b).ok() == Some((v as u32, h, d as u64))
            };
            let (p4, s, src) = match super::read_cache_nofollow(&path) {
                Ok(b) if hdr(&b) => (
                    dev.new_buffer_with_data(
                        b[FRT1_HEADER_V1_BYTES..FRT1_HEADER_V1_BYTES + np].as_ptr() as *const _,
                        np as u64,
                        opt,
                    ),
                    dev.new_buffer_with_data(
                        b[FRT1_HEADER_V1_BYTES + np..FRT1_HEADER_V1_BYTES + np + ns].as_ptr()
                            as *const _,
                        ns as u64,
                        opt,
                    ),
                    "cache",
                ),
                _ => {
                    let (p, sc) = build_stq_frt1(lm_buf, &sm);
                    let (pb, sbb) = unsafe {
                        (
                            std::slice::from_raw_parts(p.as_ptr() as *const u8, np),
                            std::slice::from_raw_parts(sc.as_ptr() as *const u8, ns),
                        )
                    };
                    let mut f = Vec::with_capacity(FRT1_HEADER_V1_BYTES + np + ns);
                    f.extend_from_slice(&encode_s1v1_header(v as u32, h, d as u64));
                    f.extend_from_slice(pb);
                    f.extend_from_slice(sbb);
                    if let Err(e) = super::write_cache_atomic(&path, &f) {
                        eprintln!("stq lmh frt1: cache not written ({e})");
                    }
                    (
                        dev.new_buffer_with_data(pb.as_ptr() as *const _, np as u64, opt),
                        dev.new_buffer_with_data(sbb.as_ptr() as *const _, ns as u64, opt),
                        "built",
                    )
                }
            };
            let sg = sign128();
            let sgv: Vec<f32> = (0..d).map(|j| sg[j % 128]).collect();
            let sgn = dev.new_buffer_with_data(sgv.as_ptr() as *const _, (4 * d) as u64, opt);
            let opts = CompileOptions::new();
            opts.set_fast_math_enabled(false);
            let fast_draft = matches!(
                std::env::var(crate::stq_kern::wave6h_cfg::ENV_W6H_DECODE).as_deref(),
                Ok("1")
            );
            let lib = dev
                .new_library_with_source(&lmh_frt1_msl_for(d, v), &opts)
                .unwrap_or_else(|e| panic!("STQ FRT1 MSL: {e}"));
            let fnames: &[&str] = if fast_draft {
                &["k_had128", "k_frt1_scan_obc_keys", "k_top32_blocks"]
            } else {
                &[
                    "k_had128",
                    "k_frt1_scan",
                    "k_stats",
                    "k_hist",
                    "k_cutoff_128",
                    "k_compact_128",
                ]
            };
            let fps: HashMap<String, ComputePipelineState> = fnames
                .iter()
                .map(|&n| {
                    let f = lib.get_function(n, None).unwrap();
                    let p = dev.new_compute_pipeline_state_with_function(&f).unwrap();
                    (n.to_string(), p)
                })
                .collect();
            let mode = if fast_draft { "obc top-32" } else { "top-128" };
            eprintln!(
                "stq lmh draft FRT1-g128 {mode} -> exact STQ-K6 block rescore {src} in {:.1}s",
                t0.elapsed().as_secs_f64()
            );
            Some(StqFrt1Draft {
                fast_draft,
                ps: fps,
                p4,
                s,
                sgn,
                xh: nb(d),
                scores: nb(v),
                mm: nb(2 * ntg_scan),
                meta: nb(4),
                hist: nb(2048),
                cnt: nb(4),
                cut: nb(4),
                cand: nb(128),
                uniq_blks: nb(crate::stq_kern::STQ_LM_DRAFT_MAX_BLKS),
                ia_rescore: nb(4),
                n_blks: nb(4),
                blk_logits: nb(crate::stq_kern::STQ_LM_DRAFT_MAX_BLKS * 128),
                tgv: nb(crate::stq_kern::STQ_LM_DRAFT_MAX_BLKS),
                tgr: nb(crate::stq_kern::STQ_LM_DRAFT_MAX_BLKS),
                oval: nb(4),
            })
        } else {
            None
        };
        let lm_argmax = build_lm_argmax(dev, d, v, sm.rate_n, lm_argmax_on);
        let mcap = crate::eng::mscr().max(MMAX_LM);
        StqLmHead {
            lm_buf: lm_buf.clone(),
            sm,
            d,
            v,
            g128,
            ntg_scan,
            ntg_hist,
            ps,
            xp: dev.new_buffer((mcap * d * 2) as u64, opt),
            logits: nb(mcap * v),
            frt1,
            lm_argmax,
            last_draft: std::cell::Cell::new(false),
        }
    }

    fn disp_stq(
        &self,
        e: &ComputeCommandEncoderRef,
        kn: &str,
        bufs: &[(&BufferRef, u64)],
        g: MTLSize,
        th: MTLSize,
        ig: Option<(&BufferRef, u64)>,
    ) {
        crate::eng::bar(e);
        e.set_compute_pipeline_state(&self.ps[kn]);
        for (i, (b, o)) in bufs.iter().enumerate() {
            e.set_buffer(i as u64, Some(b), *o);
        }
        match ig {
            Some((ib, o)) => e.dispatch_thread_groups_indirect(ib, o, th),
            None => e.dispatch_thread_groups(g, th),
        }
    }

    /// Exact STQ-K6 `M = 1` greedy argmax over all `V = 248320` rows.
    pub fn encode(
        &self,
        e: &ComputeCommandEncoderRef,
        x: &BufferRef,
        x_off: u64,
        out: &BufferRef,
        out_off: u64,
    ) {
        self.encode_mg(e, x, &[x_off], out, &[out_off], None);
        self.last_draft.set(false);
    }

    /// `M = 1` MTP draft: FRT1-g128 top-128 -> `k_stq_lm_dedup_blocks` -> exact STQ-K6 `k_stq_lm_draft_rescore` -> `k_stq_lm_argmax_blocks`.
    pub fn encode_draft(
        &self,
        e: &ComputeCommandEncoderRef,
        x: &BufferRef,
        x_off: u64,
        out: &BufferRef,
        out_off: u64,
    ) {
        let Some(fr) = &self.frt1 else {
            // `encode_phat` reads the dense logits after this fallback: always the logits-writing path.
            self.encode_mg_impl(e, x, &[x_off], out, &[out_off], None, true);
            self.last_draft.set(false);
            return;
        };
        let go_f = |kn: &str, b: &[(&BufferRef, u64)], tgs: usize, th: usize| {
            crate::eng::bar(e);
            e.set_compute_pipeline_state(&fr.ps[kn]);
            for (i, (buf, o)) in b.iter().enumerate() {
                e.set_buffer(i as u64, Some(buf), *o);
            }
            e.dispatch_thread_groups(
                MTLSize::new(tgs as u64, 1, 1),
                MTLSize::new(th as u64, 1, 1),
            );
        };
        let go0 = |kn: &str, b: &[&BufferRef], tgs: usize| {
            crate::eng::bar(e);
            e.set_compute_pipeline_state(&fr.ps[kn]);
            for (i, buf) in b.iter().enumerate() {
                e.set_buffer(i as u64, Some(buf), 0);
            }
            e.dispatch_thread_groups(MTLSize::new(tgs as u64, 1, 1), MTLSize::new(256, 1, 1));
        };
        go_f(
            "k_had128",
            &[(x, x_off), (&fr.sgn, 0), (&fr.xh, 0)],
            self.g128,
            64,
        );
        let k_scan = if fr.fast_draft {
            "k_frt1_scan_obc_keys"
        } else {
            "k_frt1_scan"
        };
        go0(
            k_scan,
            &[&fr.p4, &fr.s, &fr.xh, &fr.scores, &fr.mm],
            self.ntg_scan,
        );
        if fr.fast_draft {
            // Exact deterministic top-32 128-row blocks directly from fused OBC block keys (zero wasted minmax pass).
            go0(
                "k_top32_blocks",
                &[&fr.mm, &fr.uniq_blks, &fr.ia_rescore, &fr.n_blks],
                1,
            );
        } else {
            go0("k_stats", &[&fr.mm, &fr.meta, &fr.hist, &fr.cnt], 1);
            go0("k_hist", &[&fr.scores, &fr.meta, &fr.hist], self.ntg_hist);
            go0("k_cutoff_128", &[&fr.hist, &fr.cut], 1);
            go0(
                "k_compact_128",
                &[&fr.scores, &fr.meta, &fr.cut, &fr.cnt, &fr.cand],
                self.ntg_hist,
            );
            let nc = 128u32;
            crate::eng::bar(e);
            e.set_compute_pipeline_state(&self.ps["k_stq_lm_dedup_blocks"]);
            for (i, b) in [&fr.cand, &fr.uniq_blks, &fr.ia_rescore, &fr.n_blks]
                .iter()
                .enumerate()
            {
                e.set_buffer(i as u64, Some(b), 0);
            }
            e.set_bytes(4, 4, &nc as *const u32 as *const _);
            e.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(256, 1, 1));
        }
        // Prepare x_prep [1][d] for STQ-K6
        {
            crate::eng::bar(e);
            e.set_compute_pipeline_state(&self.ps["k_stq_h128_pre"]);
            e.set_buffer(0, Some(x), x_off);
            e.set_buffer(1, Some(&self.lm_buf), self.sm.suh);
            e.set_buffer(2, Some(&self.xp), 0);
            let cfg = [self.d as u32, 1u32, self.d as u32, 0u32];
            e.set_bytes(3, 16, cfg.as_ptr() as *const _);
            e.dispatch_thread_groups(MTLSize::new(self.g128 as u64, 1, 1), MTLSize::new(32, 1, 1));
        }
        // Indirect exact STQ-K6 rescore over deduplicated blocks
        {
            crate::eng::bar(e);
            e.set_compute_pipeline_state(&self.ps["k_stq_lm_draft_rescore"]);
            for (i, (b, o)) in [
                (&*self.lm_buf, self.sm.trellis),
                (&*self.xp, 0),
                (&*self.lm_buf, self.sm.svh),
                (&*fr.uniq_blks, 0),
                (&*fr.n_blks, 0),
                (&*fr.blk_logits, 0),
                (&*fr.tgv, 0),
                (&*fr.tgr, 0),
            ]
            .iter()
            .enumerate()
            {
                e.set_buffer(i as u64, Some(b), *o);
            }
            e.dispatch_thread_groups_indirect(&fr.ia_rescore, 0, MTLSize::new(128, 1, 1));
        }
        // Final GPU argmax over dynamic n_blks
        self.disp_stq(
            e,
            "k_stq_lm_argmax_blocks",
            &[
                (&fr.tgv, 0),
                (&fr.tgr, 0),
                (&fr.n_blks, 0),
                (out, out_off),
                (&fr.oval, 0),
            ],
            MTLSize::new(1, 1, 1),
            MTLSize::new(128, 1, 1),
            None,
        );
        self.last_draft.set(true);
    }

    pub fn encode_phat(&self, e: &ComputeCommandEncoderRef, out: &BufferRef, off: u64) {
        if self.last_draft.get() {
            if let Some(fr) = &self.frt1 {
                self.disp_stq(
                    e,
                    "k_stq_lm_phat_blocks",
                    &[
                        (&fr.blk_logits, 0),
                        (&fr.oval, 0),
                        (&fr.n_blks, 0),
                        (out, off),
                    ],
                    MTLSize::new(1, 1, 1),
                    MTLSize::new(256, 1, 1),
                    None,
                );
                return;
            }
        }
        self.disp_stq(
            e,
            "k_stq_lm_phat_dense",
            &[(&self.logits, 0), (out, off)],
            MTLSize::new(1, 1, 1),
            MTLSize::new(256, 1, 1),
            None,
        );
    }

    /// Exact STQ-K6 verification for `M = xo.len()` tokens (`k_stq_k6_mma_m{1,3,6,32}` + `k_stq_argmax_m`),
    /// supporting `Q38_DYN_DUAL` (`gate_lo` / `ia_gate(3)`) and per-token masking (`Q38_MASK_LO=1`).
    /// Wave 6B (`ERALLM_METAL_WAVE6_LM_ARGMAX=1`): ungated `M = 1..=6` runs the fused GEMV + argmax instead.
    pub fn encode_mg(
        &self,
        e: &ComputeCommandEncoderRef,
        x: &BufferRef,
        xo: &[u64],
        out: &BufferRef,
        oo: &[u64],
        gate: Option<(&BufferRef, &dyn Fn(usize, usize) -> Option<u64>)>,
    ) {
        self.encode_mg_impl(e, x, xo, out, oo, gate, false);
    }

    /// `keep_logits`: the caller reads `self.logits` afterwards (`k_stq_lm_phat_dense`), so the fused argmax (which
    /// writes no logits) is not eligible. Gated (`Q38_DYN_DUAL` / masked) and `M > 6` steps keep the baseline path.
    #[allow(clippy::too_many_arguments)]
    fn encode_mg_impl(
        &self,
        e: &ComputeCommandEncoderRef,
        x: &BufferRef,
        xo: &[u64],
        out: &BufferRef,
        oo: &[u64],
        gate: Option<(&BufferRef, &dyn Fn(usize, usize) -> Option<u64>)>,
        keep_logits: bool,
    ) {
        let m = xo.len();
        let (d, v) = (self.d, self.v);
        assert!(m >= 1 && m == oo.len());
        if let Some(la) = &self.lm_argmax {
            if !keep_logits && gate.is_none() && m <= super::LM_ARGMAX_M_MAX {
                self.encode_lm_argmax(la, e, x, xo, out, oo);
                self.last_draft.set(false);
                return;
            }
        }
        let ig = |t: usize, tgs: usize| -> Option<(&BufferRef, u64)> {
            gate.and_then(|(b, f)| f(t, tgs).map(|o| (b, o)))
        };
        let x_contig = xo
            .iter()
            .enumerate()
            .all(|(t, &o)| o == xo[0] + (4 * d * t) as u64);
        if x_contig {
            crate::eng::bar(e);
            e.set_compute_pipeline_state(&self.ps["k_stq_h128_pre"]);
            e.set_buffer(0, Some(x), xo[0]);
            e.set_buffer(1, Some(&self.lm_buf), self.sm.suh);
            e.set_buffer(2, Some(&self.xp), 0);
            let cfg = [d as u32, m as u32, d as u32, 0u32];
            e.set_bytes(3, 16, cfg.as_ptr() as *const _);
            e.dispatch_thread_groups(
                MTLSize::new(self.g128 as u64, m as u64, 1),
                MTLSize::new(32, 1, 1),
            );
        } else {
            for t in 0..m {
                crate::eng::bar(e);
                e.set_compute_pipeline_state(&self.ps["k_stq_h128_pre"]);
                e.set_buffer(0, Some(x), xo[t]);
                e.set_buffer(1, Some(&self.lm_buf), self.sm.suh);
                e.set_buffer(2, Some(&self.xp), (2 * d * t) as u64);
                let cfg = [d as u32, 1u32, d as u32, 0u32];
                e.set_bytes(3, 16, cfg.as_ptr() as *const _);
                e.dispatch_thread_groups(
                    MTLSize::new(self.g128 as u64, 1, 1),
                    MTLSize::new(32, 1, 1),
                );
            }
        }
        let ntg = v / 128;
        let opts = [0u32, 1u32, 0u32, 0u32];
        let mma_call = |kn: &str,
                        xp_o: u64,
                        lg_o: u64,
                        m_live: usize,
                        th: u64,
                        g: Option<(&BufferRef, u64)>| {
            crate::eng::bar(e);
            e.set_compute_pipeline_state(&self.ps[kn]);
            e.set_buffer(0, Some(&self.lm_buf), self.sm.trellis);
            e.set_buffer(1, Some(&self.xp), xp_o);
            e.set_buffer(2, Some(&self.lm_buf), self.sm.svh);
            e.set_buffer(3, Some(&self.logits), lg_o);
            let dims = [(d / 16) as u32, (v / 16) as u32, m_live as u32, v as u32];
            e.set_bytes(4, 16, dims.as_ptr() as *const _);
            e.set_bytes(5, 16, opts.as_ptr() as *const _);
            match g {
                Some((ib, io)) => e.dispatch_thread_groups_indirect(ib, io, MTLSize::new(th, 1, 1)),
                None => {
                    e.dispatch_thread_groups(MTLSize::new(ntg as u64, 1, 1), MTLSize::new(th, 1, 1))
                }
            }
        };
        if m == 1 {
            mma_call("k_stq_k6_mma_m1", 0, 0, 1, 128, ig(0, ntg));
        } else if m <= 3 {
            mma_call("k_stq_k6_mma_m3", 0, 0, m, 128, ig(0, ntg));
        } else if m <= 6 {
            let lo = gate.and_then(|(b, f)| f(usize::MAX, ntg).map(|o| (b, o)));
            if let Some(l) = lo {
                mma_call("k_stq_k6_mma_m3", 0, 0, 3, 128, Some(l));
                mma_call("k_stq_k6_mma_m6", 0, 0, m, 128, ig(3, ntg));
            } else {
                mma_call("k_stq_k6_mma_m6", 0, 0, m, 128, ig(0, ntg));
            }
        } else {
            for c0 in (0..m).step_by(32) {
                let mc = (m - c0).min(32);
                mma_call(
                    "k_stq_k6_mma_m32",
                    (2 * c0 * d) as u64,
                    (4 * c0 * v) as u64,
                    mc,
                    256,
                    None,
                );
            }
        }
        let o_contig = oo
            .iter()
            .enumerate()
            .all(|(t, &o)| o == oo[0] + (4 * t) as u64);
        if o_contig && gate.is_none() {
            crate::eng::bar(e);
            e.set_compute_pipeline_state(&self.ps["k_stq_argmax_m"]);
            e.set_buffer(0, Some(&self.logits), 0);
            e.set_buffer(1, Some(out), oo[0]);
            let cfg = [v as u32, m as u32, 0u32, 0u32];
            e.set_bytes(2, 16, cfg.as_ptr() as *const _);
            e.dispatch_thread_groups(MTLSize::new(1, m as u64, 1), MTLSize::new(1024, 1, 1));
        } else {
            for t in 0..m {
                crate::eng::bar(e);
                e.set_compute_pipeline_state(&self.ps["k_stq_argmax_m"]);
                e.set_buffer(0, Some(&self.logits), (4 * t * v) as u64);
                e.set_buffer(1, Some(out), oo[t]);
                let cfg = [v as u32, 1u32, 0u32, 0u32];
                e.set_bytes(2, 16, cfg.as_ptr() as *const _);
                match ig(t, 1) {
                    Some((ib, io)) => {
                        e.dispatch_thread_groups_indirect(ib, io, MTLSize::new(1024, 1, 1))
                    }
                    None => {
                        e.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(1024, 1, 1))
                    }
                }
            }
        }
        self.last_draft.set(false);
    }

    /// Wave 6B: `k_stq_k6_lm_argmax_m{M}` over all tokens (uniform x stride) or `M = 1` per token (bitwise identical
    /// partials by M-invariance), then `k_stq_lm_argmax_reduce` -> `out + oo[t]`. Zero logits writes.
    fn encode_lm_argmax(
        &self,
        la: &StqLmArgmax,
        e: &ComputeCommandEncoderRef,
        x: &BufferRef,
        xo: &[u64],
        out: &BufferRef,
        oo: &[u64],
    ) {
        let (m, d, v, nb) = (xo.len(), self.d, self.v, la.n_blks);
        let gemv = |mc: usize, x_off: u64, x_stride: u32, part_base: usize| {
            crate::eng::bar(e);
            e.set_compute_pipeline_state(&la.gemv[mc - 1]);
            e.set_buffer(0, Some(&self.lm_buf), self.sm.trellis);
            e.set_buffer(1, Some(x), x_off);
            e.set_buffer(2, Some(&self.lm_buf), self.sm.suh);
            e.set_buffer(3, Some(&self.lm_buf), self.sm.svh);
            e.set_buffer(4, Some(&la.part), 0);
            let dims = [(d / 16) as u32, (v / 16) as u32, mc as u32, nb as u32];
            e.set_bytes(5, 16, dims.as_ptr() as *const _);
            let opts = [part_base as u32, 1u32, x_stride, 0u32];
            e.set_bytes(6, 16, opts.as_ptr() as *const _);
            e.dispatch_thread_groups(
                MTLSize::new(nb as u64, 1, 1),
                MTLSize::new(super::LM_ARGMAX_THREADS, 1, 1),
            );
        };
        match super::lm_argmax_uniform_x_stride(xo, d) {
            Some(x_stride) => gemv(m, xo[0], x_stride, 0),
            None => {
                for (t, &o) in xo.iter().enumerate() {
                    assert!(o % 4 == 0, "x byte offset {o} not 4-aligned");
                    gemv(1, o, d as u32, t * nb);
                }
            }
        }
        if let Some((ob, offs)) = super::lm_argmax_batch_out_offs(oo) {
            crate::eng::bar(e);
            e.set_compute_pipeline_state(&la.reduce);
            e.set_buffer(0, Some(&la.part), 0);
            e.set_buffer(1, Some(out), ob);
            let cfg = [nb as u32, m as u32, v as u32, 0u32];
            e.set_bytes(2, 16, cfg.as_ptr() as *const _);
            e.set_bytes(3, 32, offs.as_ptr() as *const _);
            e.dispatch_thread_groups(
                MTLSize::new(m as u64, 1, 1),
                MTLSize::new(super::LM_ARGMAX_REDUCE_THREADS, 1, 1),
            );
        } else {
            let zero_offs = [0u32; 8];
            let cfg = [nb as u32, 1u32, v as u32, 0u32];
            for (t, &o) in oo.iter().enumerate() {
                assert!(o % 4 == 0, "out byte offset {o} not 4-aligned");
                crate::eng::bar(e);
                e.set_compute_pipeline_state(&la.reduce);
                e.set_buffer(0, Some(&la.part), (t * nb * super::PART_BYTES) as u64);
                e.set_buffer(1, Some(out), o);
                e.set_bytes(2, 16, cfg.as_ptr() as *const _);
                e.set_bytes(3, 32, zero_offs.as_ptr() as *const _);
                e.dispatch_thread_groups(
                    MTLSize::new(1, 1, 1),
                    MTLSize::new(super::LM_ARGMAX_REDUCE_THREADS, 1, 1),
                );
            }
        }
    }

    pub fn has_lm_argmax(&self) -> bool {
        self.lm_argmax.is_some()
    }
}
