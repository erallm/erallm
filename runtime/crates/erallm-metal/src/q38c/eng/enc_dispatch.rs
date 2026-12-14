use super::*;

impl<'a> Enc<'a> {
    pub fn new(e: &'a ComputeCommandEncoderRef, k: &'a Kern) -> Self {
        Enc {
            e: std::cell::Cell::new(Some(e)),
            cb: None,
            k,
            pf: None,
            tag: std::cell::Cell::new(""),
            lock: std::cell::Cell::new(false),
            par: std::cell::Cell::new(false),
            ian: std::cell::Cell::new(0),
            gmx: std::cell::Cell::new(0),
            prefill_mode: std::cell::Cell::new(false),
        }
    }
    /// Command-buffer-backed encoder supporting lazy compute-encoder creation and MPS handoffs
    /// (`encode_mps` ends the active compute encoder, encodes MPS on `cb`, and lets the next compute
    /// dispatch reopen a fresh encoder on the same `cb`). Caller ends the final encoder via `finish()`.
    pub fn new_cb(cb: &'a CommandBufferRef, k: &'a Kern) -> Self {
        Enc {
            e: std::cell::Cell::new(None),
            cb: Some(cb),
            k,
            pf: None,
            tag: std::cell::Cell::new(""),
            lock: std::cell::Cell::new(false),
            par: std::cell::Cell::new(false),
            ian: std::cell::Cell::new(0),
            gmx: std::cell::Cell::new(0),
            prefill_mode: std::cell::Cell::new(false),
        }
    }
    pub fn new_prof(k: &'a Kern, pf: &'a Prof<'a>) -> Self {
        Enc {
            e: std::cell::Cell::new(None),
            cb: Some(pf.cb),
            k,
            pf: Some(pf),
            tag: std::cell::Cell::new(""),
            lock: std::cell::Cell::new(false),
            par: std::cell::Cell::new(false),
            ian: std::cell::Cell::new(0),
            gmx: std::cell::Cell::new(0),
            prefill_mode: std::cell::Cell::new(false),
        }
    }
    /// RAII scope marking subsequent operator dispatches on this encoder as prompt-prefill eligible.
    pub(crate) fn enter_prefill<'b>(&'b self, on: bool) -> PrefillGuard<'b, 'a> {
        let prev = self.prefill_mode.replace(on);
        PrefillGuard(self, prev)
    }
    #[inline]
    pub(super) fn use_pf(&self, logical_mt: usize) -> bool {
        pf_dispatch_eligible(
            self.prefill_mode.get(),
            logical_mt,
            crate::prefill::prefill_pf_on(),
        )
    }
    /// R72-3 Q38_DYN_EXACT: GDN steps of M <= v use the deferred-commit k_gdn_step_mx{v}dc (m = ctl[3]), so an exact-w step
    /// commits / resumes the M = v masked steps' factor buffers (0: the per-M kernels)
    pub fn gdn_mx_set(&self, v: usize) {
        self.gmx.set(v)
    }
    /// Q38_CONC: the next dispatch does not depend on the previous one (no barrier between them)
    pub(crate) fn par_next(&self) {
        self.par.set(true)
    }
    /// R51 S2 (Q38_PLD_DYN): this step's masked indirect counts from ctl[3] (k_mact); the token t >= 3 dispatches of the
    /// classes registered so far read them (classes first seen later run direct = unmasked until the next k_mact)
    pub fn mact(&self, ctl: (&BufferRef, u64)) {
        assert!(!conc(), "R51 S2: serial encoder only");
        let n = self.k.iareg.lock().unwrap().len();
        self.run(
            "k_mact",
            &[(&self.k.ia, 0), ctl],
            IA_N * (MMAX + 1) / 64,
            64,
        );
        self.ian.set(n + 1); // 0 = off
    }
    pub fn mact_off(&self) {
        self.ian.set(0)
    }
    /// the k_mact state of another encoder of the same step (classes registered after its k_mact stay direct)
    pub fn mact_state(&self) -> usize {
        self.ian.get()
    }
    pub fn mact_set(&self, v: usize) {
        self.ian.set(v)
    }
    /// R51 S2: the indirect-args offset of token t's (x, y) dispatch when it is masked by this step's k_mact
    pub fn ia_gate(&self, t: usize, x: usize, y: usize) -> Option<u64> {
        if t < mask_lo() || t >= MMAX || self.ian.get() == 0 {
            return None;
        }
        let j = self.k.ia_class(x as u32, y as u32);
        (j + 1 < self.ian.get()).then(|| (12 * (IA_N * (1 + t) + j)) as u64)
    }
    /// Q38_DYN_DUAL (default on; R51 S2 masked M > 3 steps): stateless M-token kernels dispatched twice, the M = 3 variant
    /// gated by gate_lo (runs iff the active M <= 3) and the M variant by ia_gate(3) (iff > 3), so a w = 3 step costs ~M = 3
    pub(crate) fn dual_on(&self, mt: usize) -> bool {
        static C: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        mt > 3
            && mt <= 8
            && self.ian.get() != 0
            && *C.get_or_init(|| {
                std::env::var("Q38_DYN_DUAL")
                    .map(|v| v != "0")
                    .unwrap_or(true)
            })
    }
    /// the (x, y) dispatch active iff this step's M <= 3 (k_mact row MMAX + 1)
    pub(crate) fn gate_lo(&self, x: usize, y: usize) -> Option<u64> {
        if self.ian.get() == 0 {
            return None;
        }
        let j = self.k.ia_class(x as u32, y as u32);
        (j + 1 < self.ian.get()).then(|| (12 * (IA_N * (1 + MMAX) + j)) as u64)
    }
    pub(crate) fn disp_g(
        &self,
        e: &ComputeCommandEncoderRef,
        gate: Option<u64>,
        g: MTLSize,
        th: MTLSize,
    ) {
        match gate {
            Some(o) => e.dispatch_thread_groups_indirect(&self.k.ia, o, th),
            None => e.dispatch_thread_groups(g, th),
        }
    }
    /// token t's dispatch of an M-token step (masked when t >= the active M under R51 S2)
    pub(crate) fn disp_t(&self, e: &ComputeCommandEncoderRef, t: usize, g: MTLSize, th: MTLSize) {
        match self.ia_gate(t, g.width as usize, g.height as usize) {
            Some(o) => e.dispatch_thread_groups_indirect(&self.k.ia, o, th),
            None => e.dispatch_thread_groups(g, th),
        }
    }
    pub fn kern(&self) -> &'a Kern {
        self.k
    }
    pub(crate) fn has_kernel(&self, k: &str) -> bool {
        self.k.ps.contains_key(k)
    }
    /// kprof: pin the dispatch tag (None: back to the per-layer tags)
    pub fn tag_set(&self, t: Option<&'static str>) {
        match t {
            Some(t) => {
                self.tag.set(t);
                self.lock.set(true)
            }
            None => self.lock.set(false),
        }
    }
    /// the encoder for the next dispatch (profiling: a fresh timestamped encoder per dispatch;
    /// command-buffer mode: lazily opens a compute encoder after init or after an MPS handoff)
    pub(super) fn b(&self, name: &str) -> &'a ComputeCommandEncoderRef {
        if let Some(p) = self.pf {
            if let Some(e) = self.e.get() {
                e.end_encoding();
            }
            let e = p.next(format!("{}{}", self.tag.get(), name));
            self.e.set(Some(e));
            e
        } else if let Some(e) = self.e.get() {
            if !self.par.replace(false) {
                bar(e);
            }
            e
        } else if let Some(cb) = self.cb {
            let _ = self.par.replace(false);
            let e = step_encoder(cb);
            self.e.set(Some(e));
            e
        } else {
            panic!("Enc::b({name}): no active compute encoder and no command buffer")
        }
    }
    /// End any active compute encoder, encode an MPS pass directly into the shared `MTLCommandBuffer`
    /// (without committing or waiting), and leave `self.e` empty so the next compute dispatch opens
    /// a fresh encoder on the same command buffer.
    pub(crate) fn encode_mps(&self, name: &str, f: impl FnOnce(&CommandBufferRef)) {
        let cb = self.cb.unwrap_or_else(|| {
            panic!(
                "{}=1 ({name}): MPS handoff requires command-buffer-backed Enc (`Enc::new_cb` or `Enc::new_prof`); refusing silent fallback",
                crate::mps_pf::ENV_WAVE6_MPS_PF
            )
        });
        if let Some(e) = self.e.take() {
            e.end_encoding();
        }
        if let Some(p) = self.pf {
            p.record_mps_gap(format!("{}{}", self.tag.get(), name));
        }
        f(cb);
    }
    pub(super) fn cur(&self) -> &'a ComputeCommandEncoderRef {
        self.e.get().unwrap()
    }
    /// profiling / command-buffer mode: end the last active compute encoder
    pub fn finish(&self) {
        if self.pf.is_some() || self.cb.is_some() {
            if let Some(e) = self.e.take() {
                e.end_encoding();
            }
        }
    }
    pub fn encoder(&self) -> &'a ComputeCommandEncoderRef {
        self.b("ext")
    }
    pub(crate) fn run(&self, k: &str, bufs: &[(&BufferRef, u64)], grid: usize, tgs: u64) {
        self.run2(k, bufs, grid, 1, tgs)
    }
    /// run2 as token t's dispatch of the step (masked when t >= the active M under R51 S2)
    pub(crate) fn run2_t(
        &self,
        t: usize,
        k: &str,
        bufs: &[(&BufferRef, u64)],
        grid: usize,
        gy: usize,
        tgs: u64,
    ) {
        let ab = glue_ab_of(k);
        if ab == 1 {
            return;
        }
        for _ in 0..if ab == 2 { 2 } else { 1 } {
            let e = self.b(k);
            e.set_compute_pipeline_state(&self.k.ps[k]);
            for (i, (b, o)) in bufs.iter().enumerate() {
                e.set_buffer(i as u64, Some(b), *o);
            }
            self.disp_t(
                e,
                t,
                MTLSize::new(grid as u64, gy as u64, 1),
                MTLSize::new(tgs, 1, 1),
            );
        }
    }
    /// dispatch a (grid x gy) threadgroup grid (gy = tokens of the step for the per-token small kernels)
    pub(crate) fn run2(
        &self,
        k: &str,
        bufs: &[(&BufferRef, u64)],
        grid: usize,
        gy: usize,
        tgs: u64,
    ) {
        if self.k.skip.iter().any(|x| x == k) {
            return;
        } // Q38_SKIP: timing ablation only (wrong results)
        let ab = glue_ab_of(k);
        if ab == 1 {
            return;
        }
        for _ in 0..if ab == 2 { 2 } else { 1 } {
            let e = self.b(k);
            e.set_compute_pipeline_state(&self.k.ps[k]);
            for (i, (b, o)) in bufs.iter().enumerate() {
                e.set_buffer(i as u64, Some(b), *o);
            }
            e.dispatch_thread_groups(
                MTLSize::new(grid as u64, gy as u64, 1),
                MTLSize::new(tgs, 1, 1),
            );
        }
    }
    /// Q38_MOE_F3D: an f3d kernel on the plan's indirect grid (fd IA + off bytes)
    pub(super) fn f3d_disp(
        &self,
        k: &str,
        bufs: &[(&BufferRef, u64)],
        fd: &BufferRef,
        off: u64,
        threads: usize,
    ) {
        let e = self.b(k);
        e.set_compute_pipeline_state(&self.k.ps[k]);
        for (i, (b, o)) in bufs.iter().enumerate() {
            e.set_buffer(i as u64, Some(b), *o);
        }
        e.dispatch_thread_groups_indirect(
            fd,
            4 * crate::moe_f3d::IA as u64 + off,
            MTLSize::new(threads as u64, 1, 1),
        );
    }
    pub(super) fn u32(&self, idx: u64, v: u32) {
        self.cur().set_bytes(idx, 4, &v as *const u32 as *const _);
    }
    pub(crate) fn gemv(&self, k: &str, a: &BufferRef, m: &M, x: &BufferRef, y: &BufferRef) {
        self.gemv_o(k, a, m, (x, 0), (y, 0))
    }
    /// GEMV with buffer offsets; dense kernels pick their A8 / A4 variant from the matrix
    pub(super) fn gemv_o(
        &self,
        k: &str,
        a: &BufferRef,
        m: &M,
        x: (&BufferRef, u64),
        y: (&BufferRef, u64),
    ) {
        if m.is_bf16() {
            assert!(
                !k.ends_with("_m2"),
                "{k}: raw BF16 GEMV takes the token count explicitly (gemv_m)"
            );
            return self.bf16_dense_m(k, 1, a, m, x, y);
        }
        if let Some(c) = mma8_cfg(k, m, 1) {
            return self.mma8(&c, a, m, x, y);
        }
        let (kn, g) = if DENSE.contains(&k) {
            (
                dname(k, m.bits, 1),
                if m.bits == 4 { self.k.g4 } else { 80 },
            )
        } else {
            assert!(m.bits == 8 || k == "k_egu", "{k}: {} bits", m.bits);
            (k.to_string(), 80)
        };
        self.run(&kn, &[(a, m.q), (a, m.sb), x, y], g, 256);
    }
    /// the M-token variant of a GEMV wrapper (same body arithmetic for every M); chunks arbitrary `mt` when no exact `_m{mt}` exists.
    pub(super) fn gemv_m(
        &self,
        k: &str,
        mt: usize,
        a: &BufferRef,
        m: &M,
        x: &BufferRef,
        y: &BufferRef,
    ) {
        if m.is_bf16() {
            return self.bf16_dense_m(k, mt, a, m, (x, 0), (y, 0));
        }
        if mt == 1 {
            return self.gemv(k, a, m, x, y);
        }
        if let Some(c) = mma8_cfg(k, m, mt) {
            return self.mma8(&c, a, m, (x, 0), (y, 0));
        }
        let kn = dname(k, m.bits, mt);
        if self.k.ps.contains_key(&kn) {
            self.run(
                &kn,
                &[(a, m.q), (a, m.sb), (x, 0), (y, 0)],
                self.k.m2grid,
                256,
            );
            return;
        }
        assert!(
            k != "k_hcdown" && k != "k_out6",
            "gemv_m: K-sliced kernel {kn} not compiled for mt={mt}"
        );
        let max_ck = if m.bits == 4 { 2 } else { MMAX };
        let y_stride = if k == "k_gin" {
            crate::model_cfg::global_cfg().gdn_proj()
        } else {
            m.n
        };
        for c0 in (0..mt).step_by(max_ck) {
            let mc = (mt - c0).min(max_ck);
            let xo = (4 * c0 * m.k) as u64;
            let yo = (4 * c0 * y_stride) as u64;
            if mc == 1 {
                self.gemv_o(k, a, m, (x, xo), (y, yo));
            } else {
                let ckn = dname(k, m.bits, mc);
                self.run(
                    &ckn,
                    &[(a, m.q), (a, m.sb), (x, xo), (y, yo)],
                    self.k.m2grid,
                    256,
                );
            }
        }
    }
    /// Q38_A8_MMA: y[t][n] = W x[t] for mt tokens through k_mma8 (weights repacked at load)
    pub(super) fn mma8(
        &self,
        c: &crate::mma8::M8,
        a: &BufferRef,
        m: &M,
        x: (&BufferRef, u64),
        y: (&BufferRef, u64),
    ) {
        let max_ck = mscr().min(8);
        if c.mt > max_ck && !(mma16_fits(c) && self.k.ps.contains_key(&c.name())) {
            // bgen / batched prefill: chunk into <= mscr().min(8) columns compiled by mma8_cfgs() (ns == 1 only).
            assert!(
                c.ns == 1 || c.mt <= bmax(),
                "mma8: K-sliced chunking requires ns==1 (ns={}, mt={}, max_ck={max_ck})",
                c.ns,
                c.mt
            );
            for c0 in (0..c.mt).step_by(max_ck) {
                let cc = mma8_chunk_n(c, c0, max_ck);
                self.mma8(
                    &cc,
                    a,
                    m,
                    (x.0, x.1 + (4 * c0 * c.xst) as u64),
                    (y.0, y.1 + (4 * c0 * c.yst) as u64),
                );
            }
            return;
        }
        let one = |c: &crate::mma8::M8, g: Option<u64>| {
            let kn = c.name();
            let e = self.b(&kn);
            e.set_compute_pipeline_state(
                self.k
                    .ps
                    .get(&kn)
                    .unwrap_or_else(|| panic!("{kn}: not compiled (Q38_A8_MMA)")),
            );
            e.set_buffer(0, Some(a), m.q);
            e.set_buffer(1, Some(a), m.sb);
            e.set_buffer(2, Some(x.0), x.1);
            e.set_buffer(3, Some(y.0), y.1);
            self.disp_g(e, g, g1(c.tgs()), MTLSize::new(c.threads() as u64, 1, 1));
        };
        if self.dual_on(c.mt) {
            let c3 = mma8_lo(c);
            one(&c3, self.gate_lo(c3.tgs(), 1));
            self.par_next();
            one(c, self.ia_gate(3, c.tgs(), 1));
            return;
        }
        one(c, None);
    }

    /// route-A GEMV y = W x of a 3-bit matrix (rotation of x inside the kernel): `direct` -> the KS K-slice partials go
    /// to y as [KS][N] (consumers that sum K-slice partials: hc_mid, sum_write), else via s.fp + k_frsum
    pub(crate) fn frt(
        &self,
        s: &Scr,
        a: &BufferRef,
        m: &M,
        x: (&BufferRef, u64),
        y: (&BufferRef, u64),
        direct: bool,
    ) {
        self.frt_x(s, a, m, x, y, direct, 1)
    }
    /// `xm` > 1: token-stride variant (K-sliced M-token input layout, x / y offset to token t by the caller; direct only)
    pub(super) fn frt_x(
        &self,
        s: &Scr,
        a: &BufferRef,
        m: &M,
        x: (&BufferRef, u64),
        y: (&BufferRef, u64),
        direct: bool,
        xm: usize,
    ) {
        assert!(m.fr);
        if xm == 1 && crate::bpm::bpm_m1() && matches!(m.k, 2560 | 640 | 6144) {
            // Q38_BPM: the M = 1 step through the same BP-SWAR arithmetic as M = 2 (MTP verify == plain decode bit for bit)
            assert!(m.k != 6144 || direct);
            return self.bpm(
                a,
                m,
                x,
                y,
                if m.k == 6144 {
                    [0, 1024, 0, m.n as u32]
                } else {
                    [0; 4]
                },
                1,
            );
        }
        let c = crate::frt::Cfg {
            xm,
            ..crate::frt::cfg_for(m.k, m.n, m.bits)
        };
        assert!(xm == 1 || (direct && c.ks > 1));
        let to_y = c.ks == 1 || direct;
        let kn = c.name();
        let e = self.b(&kn);
        e.set_compute_pipeline_state(
            self.k
                .ps
                .get(&kn)
                .unwrap_or_else(|| panic!("{kn}: not compiled (FRT_SITES)")),
        );
        e.set_buffer(0, Some(a), m.q);
        e.set_buffer(1, Some(a), m.sb);
        e.set_buffer(2, Some(x.0), x.1);
        if to_y {
            e.set_buffer(3, Some(y.0), y.1)
        } else {
            e.set_buffer(3, Some(&s.fp), 0)
        }
        e.set_buffer(4, Some(a), m.sg);
        e.dispatch_thread_groups(g1(c.tgs()), MTLSize::new(c.threads() as u64, 1, 1));
        if !to_y {
            let e = self.b("k_frsum");
            e.set_compute_pipeline_state(&self.k.ps["k_frsum"]);
            e.set_buffer(0, Some(&s.fp), 0);
            e.set_buffer(1, Some(y.0), y.1);
            let nk = [m.n as u32, c.ks as u32];
            e.set_bytes(2, 8, nk.as_ptr() as *const _);
            e.dispatch_thread_groups(g1(m.n.div_ceil(256)), MTLSize::new(256, 1, 1));
        }
    }
    /// BP-SWAR-M GEMV of `mt` tokens (bpm.rs): st = (x token stride, x slice stride, y token stride, y slice stride) in floats
    pub(super) fn bpm(
        &self,
        a: &BufferRef,
        m: &M,
        x: (&BufferRef, u64),
        y: (&BufferRef, u64),
        st: [u32; 4],
        mt: usize,
    ) {
        let c = crate::bpm::cfg(m.k, m.n, m.bits, mt);
        let kn = c.name();
        let e = self.b(&kn);
        e.set_compute_pipeline_state(
            self.k
                .ps
                .get(&kn)
                .unwrap_or_else(|| panic!("{kn}: not compiled (Q38_BPM)")),
        );
        e.set_buffer(0, Some(a), m.q);
        e.set_buffer(1, Some(a), m.sb);
        e.set_buffer(2, Some(x.0), x.1);
        e.set_buffer(3, Some(y.0), y.1);
        let mut st = st;
        if c.fold {
            st[1] = (c.k / 2) as u32;
            let (pp, ct) = self.k.bfold.as_ref().unwrap();
            e.set_buffer(6, Some(pp), 0);
            e.set_buffer(7, Some(ct), 0);
        }
        e.set_buffer(4, Some(a), m.sg);
        e.set_bytes(5, 16, st.as_ptr() as *const _);
        e.dispatch_thread_groups(g1(c.tgs()), MTLSize::new(c.threads() as u64, 1, 1));
    }
}
