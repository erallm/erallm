use super::*;

impl<'a> Enc<'a> {
    /// trellis-w15 STQ dense K6 projection:
    /// - M = 1..3 (`k6_gemv_on()`): fused `H128_pre` K-split GEMV (`S == 1`: single-pass `k_stq_k6_gemv_m*`;
    ///   `S > 1`: Multi-TG Split-K `k_stq_k6_sk_m*` + deterministic `k_stq_k6_red_h128`), eliminating `k_stq_h128_pre`.
    /// - M = 4..6 with ADR-0003 Wave 4 `ERALLM_METAL_K6_M6=1` (unmasked step): the same GEMV / Split-K path through
    ///   `k_stq_k6_{gemv,sk}_m{4,5,6}` (`wave4_k6_m6.metal`), one weight pass instead of `h128_pre` + MMA.
    /// - otherwise M > 3 or `Q38_K6_GEMV=0`: `k_stq_h128_pre` -> `simdgroup_matrix` MMA (`k_stq_k6_mma_m*`).
    pub(crate) fn stq_dense(
        &self,
        s: &Scr,
        a: &BufferRef,
        m: &StqM,
        x: (&BufferRef, u64),
        x_stride: usize,
        x_ksliced: bool,
        y: (&BufferRef, u64),
        y_stride: usize,
        y_col_off: usize,
        mt: usize,
    ) {
        assert_eq!(m.rate_n, 96, "stq_dense expects K6 n=96, got {}", m.rate_n);
        assert!(m.k % 128 == 0 && m.n % 128 == 0);
        let it = (m.k / 16) as u32;
        let ot = (m.n / 16) as u32;
        let ntg = m.n / 128;
        if ((1..=3).contains(&mt) || self.w4_k6_gemv_on(s, mt)) && k6_gemv_on() {
            let xs = (x_stride, x_ksliced);
            self.stq_dense_gemv(s, a, m, x, xs, y, (y_stride, y_col_off), mt);
            return;
        }
        let opts = [y_col_off as u32, 1u32, 0u32, 0u32];
        // Astra R2 M3: the unpack-once gate runs before the `k_stq_k6_mma_pf` lookup, so `DENSE_SMEM=1` with
        // `M >= 256` always reaches `k6_dense_gate` (fail-fast) and never falls through to the legacy M32 path.
        if self.use_pf(mt) {
            let (xs, ys) = ((x_stride, x_ksliced), (y_stride, y_col_off));
            // ADR-0003 Wave 6D: `K6_SMAT=1` (exclusive with UNPACK_K6 / DENSE_SMEM at open) replaces `k_stq_k6_mma_pf`.
            if s.w6d.k6_smat {
                return self.w6d_k6_smat(s, a, m, x, xs, y, ys, mt);
            }
            // ADR-0003 Wave 6I-1: `MPS_PF=1` (exclusive with K6_SMAT / UNPACK_K6 / DENSE_SMEM at open) for M >= 64.
            if let Some(mps) =
                crate::mps_pf::require_scr(s.mps_pf_on, s.mps_pf.as_ref(), "K6 prefill")
            {
                if mt >= crate::mps_pf::MPS_PF_MIN_M {
                    return self.w6i_k6_mps_pf(s, mps, a, m, x, xs, y, ys, mt);
                }
            }
            let dense = || self.w2_k6_dense(s, a, m, x, xs, y, ys, mt);
            match crate::wave2::k6_pf_route(dense, self.k.ps.contains_key("k_stq_k6_mma_pf")) {
                Ok(crate::wave2::K6PfRoute::UnpackDone) => return,
                Ok(crate::wave2::K6PfRoute::MmaPf) => {
                    return self.stq_dense_pf(s, a, m, x, xs, y, ys, mt);
                }
                Ok(crate::wave2::K6PfRoute::Legacy) => {}
                Err(e) => panic!("{e}"),
            }
        }
        // Pre-rotate input x -> s.stq_xp [mt][K] f16 (handles K-sliced s.xo when x_ksliced == true)
        {
            let e = self.b("k_stq_h128_pre");
            e.set_compute_pipeline_state(&self.k.ps["k_stq_h128_pre"]);
            e.set_buffer(0, Some(x.0), x.1);
            e.set_buffer(1, Some(a), m.suh);
            e.set_buffer(2, Some(&s.stq_xp), 0);
            let cfg = [m.k as u32, mt as u32, x_stride as u32, x_ksliced as u32];
            e.set_bytes(3, 16, cfg.as_ptr() as *const _);
            e.dispatch_thread_groups(
                MTLSize::new((m.k / 128) as u64, mt as u64, 1),
                MTLSize::new(32, 1, 1),
            );
        }
        let mma_one =
            |kn: &str, xp_off: u64, y_off: u64, m_live: usize, threads: u64, gate: Option<u64>| {
                let e = self.b(kn);
                e.set_compute_pipeline_state(&self.k.ps[kn]);
                e.set_buffer(0, Some(a), m.trellis);
                e.set_buffer(1, Some(&s.stq_xp), xp_off);
                e.set_buffer(2, Some(a), m.svh);
                e.set_buffer(3, Some(y.0), y_off);
                let dims = [it, ot, m_live as u32, y_stride as u32];
                e.set_bytes(4, 16, dims.as_ptr() as *const _);
                e.set_bytes(5, 16, opts.as_ptr() as *const _);
                self.disp_g(e, gate, g1(ntg), MTLSize::new(threads, 1, 1));
            };
        if mt == 1 {
            mma_one("k_stq_k6_mma_m1", 0, y.1, 1, 128, None);
        } else if mt <= 3 {
            mma_one("k_stq_k6_mma_m3", 0, y.1, mt, 128, None);
        } else if mt <= 6 {
            if self.dual_on(mt) {
                mma_one("k_stq_k6_mma_m3", 0, y.1, 3, 128, self.gate_lo(ntg, 1));
                self.par_next();
                mma_one("k_stq_k6_mma_m6", 0, y.1, mt, 128, self.ia_gate(3, ntg, 1));
            } else {
                mma_one("k_stq_k6_mma_m6", 0, y.1, mt, 128, None);
            }
        } else {
            for c0 in (0..mt).step_by(32) {
                let mc = (mt - c0).min(32);
                mma_one(
                    "k_stq_k6_mma_m32",
                    (2 * c0 * m.k) as u64,
                    y.1 + (4 * c0 * y_stride) as u64,
                    mc,
                    256,
                    None,
                );
            }
        }
    }
    /// M = 1..3 (and Wave 4 M = 4..6) K6 path: single-pass `k_stq_k6_gemv_m*` (`S == 1`) or Split-K
    /// `k_stq_k6_sk_m*` + `k_stq_k6_red_h128`.
    #[allow(clippy::too_many_arguments)]
    fn stq_dense_gemv(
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
        let (it, ot, ntg) = ((m.k / 16) as u32, (m.n / 16) as u32, m.n / 128);
        let sk = if k6_splitk_on() {
            crate::stq_kern::k6_split_k(m.k, m.n)
        } else {
            1
        };
        if sk == 1 {
            let kn = crate::stq_kern::k6_gemv_name(mt);
            let e = self.b(&kn);
            e.set_compute_pipeline_state(&self.k.ps[&kn]);
            e.set_buffer(0, Some(a), m.trellis);
            e.set_buffer(1, Some(x.0), x.1);
            e.set_buffer(2, Some(a), m.suh);
            e.set_buffer(3, Some(a), m.svh);
            e.set_buffer(4, Some(y.0), y.1);
            let dims = [it, ot, mt as u32, y_stride as u32];
            let opts = [y_col_off as u32, 1u32, x_stride as u32, x_ksliced as u32];
            e.set_bytes(5, 16, dims.as_ptr() as *const _);
            e.set_bytes(6, 16, opts.as_ptr() as *const _);
            self.disp_g(
                e,
                None,
                g1(ntg),
                MTLSize::new(crate::stq_kern::k6_gemv_threads(mt), 1, 1),
            );
            return;
        }
        assert!(
            sk * mt * m.n * 4 <= s.stq_k6p.length() as usize,
            "stq_k6p overflow: S={sk} M={mt} N={} > {} B",
            m.n,
            s.stq_k6p.length()
        );
        {
            let kn = crate::stq_kern::k6_sk_name(mt);
            let e = self.b(&kn);
            e.set_compute_pipeline_state(&self.k.ps[&kn]);
            e.set_buffer(0, Some(a), m.trellis);
            e.set_buffer(1, Some(x.0), x.1);
            e.set_buffer(2, Some(a), m.suh);
            e.set_buffer(3, Some(&s.stq_k6p), 0);
            let dims = [it, ot, mt as u32, sk as u32];
            let opts = [0u32, 0u32, x_stride as u32, x_ksliced as u32];
            e.set_bytes(4, 16, dims.as_ptr() as *const _);
            e.set_bytes(5, 16, opts.as_ptr() as *const _);
            e.dispatch_thread_groups(
                MTLSize::new(ntg as u64, sk as u64, 1),
                MTLSize::new(crate::stq_kern::k6_sk_threads(mt), 1, 1),
            );
        }
        let e = self.b("k_stq_k6_red_h128");
        e.set_compute_pipeline_state(&self.k.ps["k_stq_k6_red_h128"]);
        e.set_buffer(0, Some(&s.stq_k6p), 0);
        e.set_buffer(1, Some(a), m.svh);
        e.set_buffer(2, Some(y.0), y.1);
        let dims = [m.n as u32, mt as u32, sk as u32, y_stride as u32];
        let opts = [y_col_off as u32, 1u32, 0u32, 0u32];
        e.set_bytes(3, 16, dims.as_ptr() as *const _);
        e.set_bytes(4, 16, opts.as_ptr() as *const _);
        e.dispatch_thread_groups(
            MTLSize::new(ntg as u64, mt as u64, 1),
            MTLSize::new(32, 1, 1),
        );
    }
    /// Baseline M2 prefill K6 path: `k_stq_h128_pre_pf` -> 2D-grid `k_stq_k6_mma_pf` (fused H128 + svh epilogue).
    #[allow(clippy::too_many_arguments)]
    fn stq_dense_pf(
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
        let (it, ot, ntg) = ((m.k / 16) as u32, (m.n / 16) as u32, m.n / 128);
        let opts = [y_col_off as u32, 1u32, 0u32, 0u32];
        {
            let e = self.b("k_stq_h128_pre_pf");
            e.set_compute_pipeline_state(&self.k.ps["k_stq_h128_pre_pf"]);
            e.set_buffer(0, Some(x.0), x.1);
            e.set_buffer(1, Some(a), m.suh);
            e.set_buffer(2, Some(&s.stq_xp), 0);
            let cfg = [m.k as u32, mt as u32, x_stride as u32, x_ksliced as u32];
            e.set_bytes(3, 16, cfg.as_ptr() as *const _);
            e.dispatch_thread_groups(
                MTLSize::new((m.k / 128) as u64, mt.div_ceil(4) as u64, 1),
                MTLSize::new(128, 1, 1),
            );
        }
        let e = self.b("k_stq_k6_mma_pf");
        e.set_compute_pipeline_state(&self.k.ps["k_stq_k6_mma_pf"]);
        e.set_buffer(0, Some(a), m.trellis);
        e.set_buffer(1, Some(&s.stq_xp), 0);
        e.set_buffer(2, Some(a), m.svh);
        e.set_buffer(3, Some(y.0), y.1);
        let dims = [it, ot, mt as u32, y_stride as u32];
        e.set_bytes(4, 16, dims.as_ptr() as *const _);
        e.set_bytes(5, 16, opts.as_ptr() as *const _);
        e.dispatch_thread_groups(
            MTLSize::new(ntg as u64, mt.div_ceil(32) as u64, 1),
            MTLSize::new(256, 1, 1),
        );
    }
    /// Wave 6I-1 MPS dense K6 prefill (`ERALLM_METAL_WAVE6_MPS_PF=1`, `mt >= 64`):
    /// `k_stq_k6_h128_pre_w6i -> k_stq_k6_unpack_f16_w6i -> MPS(xh * w^T -> inner f32) -> k_stq_k6_post_h128_w6i`.
    /// Fails fast (`panic!`) on any unmet buffer/shape/command-buffer contract (zero silent fallback).
    #[allow(clippy::too_many_arguments)]
    fn w6i_k6_mps_pf(
        &self,
        s: &Scr,
        mps: &crate::mps_pf::MpsPfScr,
        a: &BufferRef,
        m: &StqM,
        x: (&BufferRef, u64),
        (x_stride, x_ksliced): (usize, bool),
        y: (&BufferRef, u64),
        (y_stride, y_col_off): (usize, usize),
        mt: usize,
    ) {
        use crate::mps_pf::{ENV_WAVE6_MPS_PF, K_K6_POST, K_K6_PRE, K_K6_UNPACK, MPS_PF_MIN_M};
        let fail = |why: String| -> ! {
            panic!("ADR-0003 Wave 6I-1 K6 MPS prefill ({ENV_WAVE6_MPS_PF}=1, K={}, N={}, M={mt}): {why}; refusing silent fallback", m.k, m.n)
        };
        if m.rate_n != 96 || m.k == 0 || m.n == 0 || m.k % 128 != 0 || m.n % 128 != 0 {
            fail(format!("unsupported K6 shape rate_n={}", m.rate_n));
        }
        if mt < MPS_PF_MIN_M || mt > mps.alloc_m {
            fail(format!(
                "mt={mt} out of range {MPS_PF_MIN_M}..={}",
                mps.alloc_m
            ));
        }
        if x.1 % 16 != 0 || x_stride < m.k || x_stride % 4 != 0 {
            fail(format!(
                "invalid input layout x_off={} x_stride={x_stride}",
                x.1
            ));
        }
        if y_col_off.checked_add(m.n).is_none_or(|end| end > y_stride) {
            fail(format!(
                "output column range {y_col_off} + {} > y_stride {y_stride}",
                m.n
            ));
        }
        let u32_of = |label: &str, v: usize| {
            u32::try_from(v).unwrap_or_else(|_| fail(format!("{label}={v} exceeds u32::MAX")))
        };
        let need_xp = mt.checked_mul(m.k).and_then(|v| v.checked_mul(2));
        if !need_xp.is_some_and(|b| (b as u64) <= s.stq_xp.length()) {
            fail(format!(
                "s.stq_xp {} B < {mt}x{} FP16",
                s.stq_xp.length(),
                m.k
            ));
        }
        // Wave 6J-1 hybrid K6 routing: small shapes (N <= 640 || K <= 512) run fused SMAT in wave6i_mps_pf.metal.
        if crate::mps_pf::k6_use_smat(m.k, m.n) {
            let (xs, ys) = ((x_stride, x_ksliced), (y_stride, y_col_off));
            mps.encode_k6_smat(|n| self.b(n), &s.stq_xp, a, m, x, xs, y, ys, mt);
            return;
        }
        let need_xsc = mt.checked_mul(4);
        if !need_xsc.is_some_and(|b| (b as u64) <= mps.xsc_f32.length()) {
            fail(format!(
                "mps.xsc_f32 {} B < {mt} FP32",
                mps.xsc_f32.length()
            ));
        }
        let (Some(w_f16), Some(inner_f32)) = (mps.w_f16.as_ref(), mps.inner_f32.as_ref()) else {
            fail("mps.w_f16/inner_f32 unallocated (all-SMAT path)".into());
        };
        let need_w = m.n.checked_mul(m.k).and_then(|v| v.checked_mul(2));
        if !need_w.is_some_and(|b| (b as u64) <= w_f16.length()) {
            fail(format!(
                "mps.w_f16 {} B < {}x{} FP16",
                w_f16.length(),
                m.n,
                m.k
            ));
        }
        let need_inner = mt.checked_mul(m.n).and_then(|v| v.checked_mul(4));
        if !need_inner.is_some_and(|b| (b as u64) <= inner_f32.length()) {
            fail(format!(
                "mps.inner_f32 {} B < {mt}x{} FP32",
                inner_f32.length(),
                m.n
            ));
        }
        let (k32, n32, m32) = (u32_of("K", m.k), u32_of("N", m.n), u32_of("M", mt));
        let (it32, ot32) = (u32_of("IT", m.k / 16), u32_of("OT", m.n / 16));
        let (xs32, ys32, yo32) = (
            u32_of("x_stride", x_stride),
            u32_of("y_stride", y_stride),
            u32_of("y_col_off", y_col_off),
        );
        {
            let e = self.b(K_K6_PRE);
            e.set_compute_pipeline_state(mps.pipe(K_K6_PRE));
            e.set_buffer(0, Some(x.0), x.1);
            e.set_buffer(1, Some(a), m.suh);
            e.set_buffer(2, Some(&s.stq_xp), 0);
            e.set_buffer(3, Some(&mps.xsc_f32), 0);
            let cfg = [k32, m32, xs32, x_ksliced as u32];
            e.set_bytes(4, 16, cfg.as_ptr() as *const _);
            e.dispatch_thread_groups(g1(mt), MTLSize::new(256, 1, 1));
        }
        {
            let e = self.b(K_K6_UNPACK);
            e.set_compute_pipeline_state(mps.pipe(K_K6_UNPACK));
            e.set_buffer(0, Some(a), m.trellis);
            e.set_buffer(1, Some(w_f16), 0);
            let dims = [it32, ot32, 0u32, ot32];
            e.set_bytes(2, 16, dims.as_ptr() as *const _);
            e.dispatch_thread_groups(
                MTLSize::new((m.n / 128) as u64, (m.k / 16) as u64, 1),
                MTLSize::new(256, 1, 1),
            );
        }
        self.encode_mps("k_stq_k6_mps_w6i", |cb| {
            mps.encode_gemm_nt_f16_f32(
                cb,
                (mt, m.n, m.k),
                (&s.stq_xp, 0),
                (w_f16, 0),
                (inner_f32, 0),
            );
        });
        {
            let e = self.b(K_K6_POST);
            e.set_compute_pipeline_state(mps.pipe(K_K6_POST));
            e.set_buffer(0, Some(inner_f32), 0);
            e.set_buffer(1, Some(&mps.xsc_f32), 0);
            e.set_buffer(2, Some(a), m.svh);
            e.set_buffer(3, Some(y.0), y.1);
            let cfg = [n32, m32, ys32, yo32];
            e.set_bytes(4, 16, cfg.as_ptr() as *const _);
            e.dispatch_thread_groups(
                MTLSize::new((m.n / 128) as u64, mt.div_ceil(4) as u64, 1),
                MTLSize::new(128, 1, 1),
            );
        }
    }
    /// M2 prefill FP32 `simdgroup_float8x8` affine-8 (`gs in {64, 128}`, zero repack) GEMM (`k_a8_mma_pf`).
    pub(crate) fn a8_mma_pf(
        &self,
        a: &BufferRef,
        m: &M,
        x: (&BufferRef, u64),
        x_stride: usize,
        y: (&BufferRef, u64),
        y_stride: usize,
        y_col_off: usize,
        mt: usize,
    ) {
        assert!(m.bits == 8 && (m.gs == 64 || m.gs == 128) && !m.fr && m.k % 64 == 0 && x_stride % 4 == 0 && (x.1 as usize) % 16 == 0,
            "a8_mma_pf invalid matrix/stride: bits={} gs={} fr={} k={} x_stride={x_stride} x_off={}", m.bits, m.gs, m.fr, m.k, x.1);
        let gs_shift: u32 = if m.gs == 64 { 6 } else { 7 };
        let e = self.b("k_a8_mma_pf");
        e.set_compute_pipeline_state(&self.k.ps["k_a8_mma_pf"]);
        e.set_buffer(0, Some(a), m.q);
        e.set_buffer(1, Some(a), m.sb);
        e.set_buffer(2, Some(x.0), x.1);
        e.set_buffer(3, Some(y.0), y.1);
        let dims = [m.n as u32, m.k as u32, mt as u32, y_stride as u32];
        let opts = [y_col_off as u32, x_stride as u32, gs_shift, 0u32];
        e.set_bytes(4, 16, dims.as_ptr() as *const _);
        e.set_bytes(5, 16, opts.as_ptr() as *const _);
        e.dispatch_thread_groups(
            MTLSize::new(m.n.div_ceil(32) as u64, mt.div_ceil(32) as u64, 1),
            MTLSize::new(256, 1, 1),
        );
    }
    /// Wave 6J-1 FP16 `simdgroup_half8x8 -> FP32` affine-8 prefill GEMM (`k_a8_h16_pf_w6i`, `MPS_PF=1`, `mt >= 64`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn w6i_a8_h16_pf(
        &self,
        mps: &crate::mps_pf::MpsPfScr,
        a: &BufferRef,
        m: &M,
        x: (&BufferRef, u64),
        x_stride: usize,
        y: (&BufferRef, u64),
        y_stride: usize,
        y_col_off: usize,
        mt: usize,
    ) {
        mps.encode_a8_h16_pf(
            |n| self.b(n),
            a,
            m,
            x,
            x_stride,
            y,
            (y_stride, y_col_off),
            mt,
        );
    }
    /// Affine 8-bit group_size=128 GEMV (`36L in_proj_{a,b}` + 7 MTP dense projections), masking by `ctl[3]` when active.
    pub(crate) fn a8_g128(
        &self,
        a: &BufferRef,
        m: &M,
        x: (&BufferRef, u64),
        x_stride: usize,
        y: (&BufferRef, u64),
        y_stride: usize,
        y_col_off: usize,
        ctl: (&BufferRef, u64),
        mt: usize,
    ) {
        assert_eq!((m.bits, m.gs), (8, 128), "a8_g128 expects 8-bit gs=128");
        if self.use_pf(mt) && self.k.ps.contains_key("k_a8_mma_pf") {
            return self.a8_mma_pf(a, m, x, x_stride, y, y_stride, y_col_off, mt);
        }
        let ntg = m.n.div_ceil(8);
        if mt == 1 {
            let e = self.b("k_a8_g128");
            e.set_compute_pipeline_state(&self.k.ps["k_a8_g128"]);
            e.set_buffer(0, Some(a), m.q);
            e.set_buffer(1, Some(a), m.sb);
            e.set_buffer(2, Some(x.0), x.1);
            e.set_buffer(3, Some(y.0), y.1);
            let dims = [m.n as u32, m.k as u32, y_col_off as u32, 0u32];
            e.set_bytes(4, 16, dims.as_ptr() as *const _);
            e.dispatch_thread_groups(g1(ntg), MTLSize::new(256, 1, 1));
        } else {
            let use_ctl = (self.ian.get() != 0 && mt <= 6) as u32;
            for c0 in (0..mt).step_by(6) {
                let mc = (mt - c0).min(6);
                let e = self.b("k_a8_g128_m");
                e.set_compute_pipeline_state(&self.k.ps["k_a8_g128_m"]);
                e.set_buffer(0, Some(a), m.q);
                e.set_buffer(1, Some(a), m.sb);
                e.set_buffer(2, Some(x.0), x.1 + (4 * c0 * x_stride) as u64);
                e.set_buffer(3, Some(y.0), y.1 + (4 * c0 * y_stride) as u64);
                e.set_buffer(4, Some(ctl.0), ctl.1);
                let dims = [m.n as u32, m.k as u32, mc as u32, y_stride as u32];
                let opts = [
                    y_col_off as u32,
                    x_stride as u32,
                    if c0 == 0 { use_ctl } else { 0u32 },
                    0u32,
                ];
                e.set_bytes(5, 16, dims.as_ptr() as *const _);
                e.set_bytes(6, 16, opts.as_ptr() as *const _);
                e.dispatch_thread_groups(g1(ntg), MTLSize::new(256, 1, 1));
            }
        }
    }
    /// PLE staging unpack: dispatches PR-B `k_ple_spec1_unif` (Q4PLES1 RAM-resident O(1)), `k_ple_emb_bf16`, or legacy 4-bit `k_ple_emb`.
    pub(super) fn ple_emb(
        &self,
        stage: (&BufferRef, u64),
        emb: (&BufferRef, u64),
        ctl: (&BufferRef, u64),
        mt: usize,
    ) {
        let cfg = crate::model_cfg::global_cfg();
        if q4ples1() {
            assert!(
                self.k.q4ples1.is_some(),
                "ple_emb: q4ples1 is active but Kern::bind_q4ples1 was not called before dispatch"
            );
        }
        if let Some(sp) = &self.k.q4ples1 {
            let e = self.b("k_ple_spec1_unif");
            e.set_compute_pipeline_state(&self.k.ps["k_ple_spec1_unif"]);
            for (i, (sb, delta)) in sp.code_shards.iter().enumerate() {
                e.set_buffer(i as u64, Some(sb), *delta);
            }
            e.set_buffer(4, Some(&sp.scales_buf), 0);
            e.set_buffer(5, Some(stage.0), stage.1);
            e.set_buffer(6, Some(&sp.mult_mask), 0);
            e.set_buffer(7, Some(&sp.scale_lo_step), 0);
            e.set_buffer(8, Some(&sp.mu_fp8), 0);
            e.set_buffer(9, Some(&sp.mu_scale), 0);
            e.set_buffer(10, Some(emb.0), emb.1);
            e.set_buffer(11, Some(ctl.0), ctl.1);
            let cfg0 = [
                sp.code_bytes,
                sp.shard_rows,
                nslot() as u32,
                sp.scales_delta,
            ];
            let cfg1 = [sp.flags, sp.total_rows, sp.weight_scale.to_bits(), 0u32];
            e.set_bytes(12, 16, cfg0.as_ptr() as *const _);
            e.set_bytes(13, 16, cfg1.as_ptr() as *const _);
            e.dispatch_thread_groups(
                MTLSize::new(cfg.ple_heads as u64, mt as u64, 1),
                MTLSize::new(32, 1, 1),
            );
        } else if ple_bf16() {
            let e = self.b("k_ple_emb_bf16");
            e.set_compute_pipeline_state(&self.k.ps["k_ple_emb_bf16"]);
            e.set_buffer(0, Some(stage.0), stage.1);
            e.set_buffer(1, Some(emb.0), emb.1);
            e.set_buffer(2, Some(ctl.0), ctl.1);
            let ns = nslot() as u32;
            let ws = ple_weight_scale();
            e.set_bytes(3, 4, &ns as *const u32 as *const _);
            e.set_bytes(4, 4, &ws as *const f32 as *const _);
            e.dispatch_thread_groups(
                MTLSize::new((cfg.d / 256) as u64, mt as u64, 1),
                MTLSize::new(256, 1, 1),
            );
        } else {
            self.run2("k_ple_emb", &[stage, emb, ctl], cfg.d / 256, mt, 256);
        }
    }
    /// PLE key|value projection for arbitrary `mt` (`stq_dense`, `a8_mma_pf`, `a8_g128`, or chunked `k_plekv`).
    pub(crate) fn ple_kv(
        &self,
        s: &Scr,
        a: &BufferRef,
        p: &PleW,
        ctl: (&BufferRef, u64),
        mt: usize,
    ) {
        let cfg = crate::model_cfg::global_cfg();
        let (d, h, ple_kv_n) = (cfg.d, cfg.h(), (cfg.hc + 1) * cfg.d);
        if let Some((sk, sv)) = p.stq_kv {
            self.stq_dense(
                s,
                a,
                &sk,
                (&s.emb, 0),
                d,
                false,
                (&s.proj, 0),
                ple_kv_n,
                0,
                mt,
            );
            self.stq_dense(
                s,
                a,
                &sv,
                (&s.emb, 0),
                d,
                false,
                (&s.proj, 0),
                ple_kv_n,
                h,
                mt,
            );
        } else if self.use_pf(mt)
            && !p.kv.fr
            && p.kv.bits == 8
            && (p.kv.gs == 64 || p.kv.gs == 128)
            && mma8_cfg("k_plekv", &p.kv, mt).is_none()
            && self.k.ps.contains_key("k_a8_mma_pf")
        {
            if let Some(mps) = crate::mps_pf::require_scr(s.mps_pf_on, s.mps_pf.as_ref(), "PLE kv")
                .filter(|_| mt >= crate::mps_pf::MPS_PF_MIN_M)
            {
                self.w6i_a8_h16_pf(mps, a, &p.kv, (&s.emb, 0), d, (&s.proj, 0), ple_kv_n, 0, mt);
            } else {
                self.a8_mma_pf(a, &p.kv, (&s.emb, 0), d, (&s.proj, 0), ple_kv_n, 0, mt);
            }
        } else if p.kv.gs == 128 {
            self.a8_g128(a, &p.kv, (&s.emb, 0), d, (&s.proj, 0), ple_kv_n, 0, ctl, mt);
        } else if !self.w6h_ple_kv(s, a, &p.kv, ctl, mt) {
            self.dense(s, "k_plekv", mt, a, &p.kv, &s.emb, &s.proj);
        }
    }
    /// dense GEMV of `mt` tokens: route A (3-bit, M = 1) or the A8 / A4 kernels
    pub(super) fn dense(
        &self,
        s: &Scr,
        k: &str,
        mt: usize,
        a: &BufferRef,
        m: &M,
        x: &BufferRef,
        y: &BufferRef,
    ) {
        let gproj = crate::model_cfg::global_cfg().gdn_proj();
        if m.fr {
            if mt == 1 {
                return self.frt(s, a, m, (x, 0), (y, 0), k == "k_hcdown" || k == "k_out6");
            }
            // M > 1 (MTP verify): the M = 1 FRT kernels once per token (s.fp reused in order; serial dispatches)
            // (HC sites at M > 1: only the head / MTP mixers, inj = false; the layer HCs go through HC2)
            if k != "k_hcdown" && k != "k_hcup" && crate::bpm::use_bpm(m.k, m.n, m.bits, mt) {
                // BP-SWAR-M: one weight pass for the M tokens; st = (x token stride, x slice stride, y token stride, y slice stride)
                let c = crate::bpm::cfg(m.k, m.n, m.bits, mt);
                let st: [u32; 4] = if k == "k_out6" {
                    [1024, (mt * 1024) as u32, m.n as u32, (mt * m.n) as u32]
                } else {
                    assert!(c.ks == 1 || c.fold);
                    [
                        m.k as u32,
                        0,
                        if k == "k_gin" {
                            gproj as u32
                        } else {
                            m.n as u32
                        },
                        0,
                    ]
                };
                return self.bpm(a, m, (x, 0), (y, 0), st, mt);
            }
            for t in 0..mt as u64 {
                if k == "k_out6" || k == "k_hcdown" {
                    // K-sliced input [KS][M][1024] -> partials [KS][M][N] (the k_sum_write / k_hc_mid layouts)
                    let c = crate::frt::cfg_for(m.k, m.n, m.bits);
                    assert!(
                        m.k / c.ks == 1024 && mt <= MMAX,
                        "{k} FRT at M = {mt}: ks {}",
                        c.ks
                    );
                    self.frt_x(
                        s,
                        a,
                        m,
                        (x, 4 * 1024 * t),
                        (y, 4 * m.n as u64 * t),
                        true,
                        mt,
                    );
                } else {
                    // per-token output stride: the A8 M-token layout (gin: GPROJ = qkvz | a | b; FRT4a pad rows land in the next token's
                    // slot before that token's own GEMV overwrites it)
                    let ys = if k == "k_gin" { gproj } else { m.n } as u64;
                    self.frt(s, a, m, (x, 4 * m.k as u64 * t), (y, 4 * ys * t), false);
                }
            }
            return;
        }
        self.gemv_m(k, mt, a, m, x, y)
    }

    /// Copy GDN conv-window `cs[src_cs]` -> `cs[dst_cs]` so decode step `c` reads exact parity slot.
    pub fn sync_gdn_conv(&self, ly: &Layer, src_cs: usize, dst_cs: usize) {
        if src_cs == dst_cs {
            return;
        }
        if let Mix::Gdn { cs, .. } = &ly.mix {
            let n = (3 * crate::model_cfg::global_cfg().gdn_ch()) as u32;
            self.run_u32(
                "k_cp32",
                &[(&cs[src_cs], 0), (&cs[dst_cs], 0)],
                (2, n),
                &[],
                (n as usize).div_ceil(256),
                256,
            );
        }
    }

    /// Copy `s.h` row `row` -> row `0` (`h_dim` floats) so head `mixer` can consume the last prefill token directly.
    pub fn copy_h_row_to_0(&self, s: &Scr, row: usize) {
        if row == 0 {
            return;
        }
        let h_dim = crate::model_cfg::global_cfg().h();
        self.run_u32(
            "k_cp32",
            &[(&s.h, (4 * h_dim * row) as u64), (&s.h, 0)],
            (2, h_dim as u32),
            &[],
            h_dim.div_ceil(256),
            256,
        );
    }
    pub(super) fn bfdot(
        &self,
        a: &BufferRef,
        w: u64,
        x: &BufferRef,
        y: &BufferRef,
        len: usize,
        rows: usize,
    ) {
        let e = self.b("k_bfdot");
        e.set_compute_pipeline_state(&self.k.ps["k_bfdot"]);
        e.set_buffer(0, Some(a), w);
        e.set_buffer(1, Some(x), 0);
        e.set_buffer(2, Some(y), 0);
        self.u32(3, len as u32);
        e.dispatch_thread_groups(g1(rows), MTLSize::new(256, 1, 1));
    }
    /// dispatch with buffers `b0` at 0.., a u32 at index `u.0`, buffers `b1` after it
    pub(crate) fn run_u32(
        &self,
        k: &str,
        b0: &[(&BufferRef, u64)],
        u: (u64, u32),
        b1: &[(&BufferRef, u64)],
        grid: usize,
        tgs: u64,
    ) {
        let e = self.b(k);
        e.set_compute_pipeline_state(&self.k.ps[k]);
        for (i, (b, o)) in b0.iter().enumerate() {
            e.set_buffer(i as u64, Some(b), *o);
        }
        self.u32(u.0, u.1);
        for (i, (b, o)) in b1.iter().enumerate() {
            e.set_buffer(u.0 + 1 + i as u64, Some(b), *o);
        }
        e.dispatch_thread_groups(g1(grid), MTLSize::new(tgs, 1, 1));
    }
    /// a hyper_connection_mixer with given weights (the MTP head's) -> s.mixed
    pub fn mixer_w(&self, s: &Scr, a: &BufferRef, w: &HcW) {
        self.mixer_wm(s, a, w, 1)
    }
    pub fn mixer_wm(&self, s: &Scr, a: &BufferRef, w: &HcW, mt: usize) {
        if !self.lock.get() {
            self.tag.set("M:");
        }
        self.hc(s, a, w, false, mt);
    }
    /// final hyper_connection_mixer -> s.mixed
    pub fn mixer(&self, s: &Scr, hd: &Head) {
        self.mixer_m(s, hd, 1)
    }
    /// final hyper_connection_mixer of `mt` tokens -> s.mixed + t * D
    pub fn mixer_m(&self, s: &Scr, hd: &Head, mt: usize) {
        self.tag.set("H:");
        self.hc(s, &hd.a, &hd.mx, false, mt);
    }
    /// dense logits of s.mixed -> s.lg
    pub fn logits(&self, s: &Scr, hd: &Head) {
        self.logits_t(s, hd, 0)
    }
    /// dense logits of token t's mixed row (s.mixed + t * D) -> s.lg
    pub fn logits_t(&self, s: &Scr, hd: &Head, t: usize) {
        let cfg = crate::model_cfg::global_cfg();
        if let Some((lb, sm)) = &hd.stq_lm {
            self.stq_dense(
                s,
                lb,
                sm,
                (&s.mixed, (4 * cfg.d * t) as u64),
                cfg.d,
                false,
                (&s.lg, 0),
                cfg.vocab,
                0,
                1,
            );
        } else {
            self.run(
                "k_lm",
                &[
                    (&hd.lm_q, 0),
                    (&hd.lm_sb, 0),
                    (&s.mixed, (4 * cfg.d * t) as u64),
                    (&s.lg, 0),
                ],
                640,
                256,
            );
        }
    }
    /// dense argmax of s.lg -> toks[oi]
    pub fn argmax(&self, s: &Scr, oi: usize) {
        let v = crate::model_cfg::global_cfg().vocab;
        let e = self.b("k_argmax");
        e.set_compute_pipeline_state(&self.k.ps["k_argmax"]);
        e.set_buffer(0, Some(&s.lg), 0);
        e.set_buffer(1, Some(&s.toks), 0);
        self.u32(2, v as u32);
        self.u32(3, oi as u32);
        e.dispatch_thread_groups(g1(1), MTLSize::new(1024, 1, 1));
    }
}
