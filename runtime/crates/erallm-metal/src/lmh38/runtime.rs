use super::*;

impl Lmh38 {
    pub fn msl() -> &'static str {
        static S: std::sync::OnceLock<String> = std::sync::OnceLock::new();
        S.get_or_init(|| {
            MSL.replace("$VP", &VP.to_string())
                .replace("$V", &V.to_string())
                .replace("$NROT", &NROT.to_string())
                .replace("$NTG0", &NTG0.to_string())
                .replace("$NTGR", &NTGR.to_string())
                .replace("$NTGD", &NTGD.to_string())
        })
    }

    /// Build from the weights (q38c layout) and a calibration blob (tools/calib.py). `shared`: existing GPU buffers
    /// holding exactly `w.qs` and `w.sb` (e.g. the decoder's own lm_head) to reuse instead of uploading a copy.
    pub fn new(
        dev: &DeviceRef,
        w: &Weights,
        calib: &[u8],
        shared: Option<(Buffer, Buffer)>,
    ) -> Self {
        assert!(w.qs.len() == V * D && w.sb.len() == V * NG);
        let t0 = std::time::Instant::now();
        let cal = parse_calib(calib);
        // A (exact f16 values) and B = A^-1 by Newton-Schulz in f64
        let a: Vec<f64> = cal.a16.iter().map(|&h| h2f(h) as f64).collect();
        let mut b: Vec<f64> = (0..D * D).map(|i| a[(i % D) * D + i / D]).collect(); // A^T
        let mut t = vec![0f64; D * D];
        let mut t2 = vec![0f64; D * D];
        let resid = |a: &[f64], b: &[f64], t: &mut Vec<f64>| -> f64 {
            // ||I - B A||_F
            dgemm(D, D, D, b, a, t);
            let mut s = 0f64;
            for i in 0..D {
                for j in 0..D {
                    let v = t[i * D + j] - if i == j { 1.0 } else { 0.0 };
                    s += v * v
                }
            }
            s.sqrt()
        };
        let mut eps_inv = resid(&a, &b, &mut t);
        for _ in 0..10 {
            if eps_inv < 1e-13 {
                break;
            }
            dgemm(D, D, D, &a, &b, &mut t); // B <- B (2I - A B)
            for i in 0..D {
                for j in 0..D {
                    t[i * D + j] = if i == j { 2.0 } else { 0.0 } - t[i * D + j]
                }
            }
            dgemm(D, D, D, &b, &t, &mut t2);
            std::mem::swap(&mut b, &mut t2);
            eps_inv = resid(&a, &b, &mut t);
        }
        assert!(
            eps_inv < 1e-10,
            "rotation inverse not accurate: {eps_inv:e}"
        );
        let t_inv = t0.elapsed().as_secs_f64();
        // digit maps: slot -> (coordinate j, digit kk); stage 0 1024 slots (lane l: slots 32l..), stages 1..3 504 slots (lane l: 16l..)
        let mut dmap = vec![0xFFFu32; MSLOT];
        let mut first = vec![vec![0usize; D]; NST];
        for k in 0..NST {
            let mut slot = 0;
            for j in 0..D {
                first[k][j] = slot;
                for d in 0..cal.st[k].bits[j] as usize / 4 {
                    dmap[sbase(k) + slot] = (j | (d << 12)) as u32;
                    slot += 1
                }
            }
            assert!(slot <= if k == 0 { SL0 } else { SLR - 8 });
        }
        let mut stg = vec![[0f32; 4]; NST * D];
        for k in 0..NST {
            for j in 0..D {
                let bb = cal.st[k].bits[j] as u32;
                stg[k * D + j] = if bb > 0 {
                    [
                        cal.st[k].s[j],
                        (1u32 << (bb - 1)) as f32,
                        cal.st[k].w[j],
                        ((1u32 << bb) - 1) as f32,
                    ]
                } else {
                    [0.0, 0.0, cal.st[k].w[j], 0.0]
                };
            }
        }
        let mut pos = vec![0usize; V];
        for (p, &o) in cal.perm.iter().enumerate() {
            pos[o as usize] = p
        }
        let mut pl0 = vec![0u32; VP * 128];
        let mut n0 = vec![0f32; VP];
        let mut plr = vec![0u32; (NST - 1) * VP * 64];
        let mut orig: Vec<u32> = (0..VP as u32)
            .map(|p| {
                if (p as usize) < V {
                    cal.perm[p as usize]
                } else {
                    0
                }
            })
            .collect();
        for p in V..VP {
            orig[p] = 0
        }
        let (pp0, pn0, ppr) = (
            SyncPtr(pl0.as_mut_ptr()),
            SyncPtr(n0.as_mut_ptr()),
            SyncPtr(plr.as_mut_ptr()),
        );
        let maxes = std::sync::Mutex::new((0f64, 0f64, 0f64));
        const CH: usize = 1024;
        par_chunks(V, CH, |r0, r1| {
            let m = r1 - r0;
            let mut wf = vec![0f64; m * D];
            let (mut ym, mut wm, mut am) = (0f64, 0f64, 0f64);
            for r in r0..r1 {
                row_f64(w, r, &mut wf[(r - r0) * D..(r - r0 + 1) * D]);
                // |s| q + |b| per element (reference fp error bound)
                let mut aa = 0f64;
                for g in 0..NG {
                    let v = w.sb[r * NG + g];
                    let (s, b) = (bf(v as u16).abs() as f64, bf((v >> 16) as u16).abs() as f64);
                    for i in 0..GS {
                        let e = s * w.qs[r * D + g * GS + i] as f64 + b;
                        aa += e * e
                    }
                }
                am = am.max(aa.sqrt());
            }
            let mut y = vec![0f64; m * D];
            dgemm(m, D, D, &wf, &b, &mut y); // Y_r = B^T W_r  (row-major: W B)
            for r in r0..r1 {
                let (wr, tr) = (
                    &wf[(r - r0) * D..(r - r0 + 1) * D],
                    &mut y[(r - r0) * D..(r - r0 + 1) * D],
                );
                wm = wm.max(wr.iter().map(|v| v * v).sum::<f64>().sqrt());
                ym = ym.max(tr.iter().map(|v| v * v).sum::<f64>().sqrt());
                let p = pos[r];
                for k in 0..NST {
                    let sk = &cal.st[k];
                    let nw = if k == 0 { 128 } else { 64 };
                    let mut words = [0u32; 128];
                    for j in 0..D {
                        let bb = sk.bits[j] as i32;
                        if bb == 0 {
                            continue;
                        }
                        let half = (1i64 << (bb - 1)) as f64;
                        let s = sk.s[j] as f64;
                        let q = (tr[j] / s).round().clamp(-half, half - 1.0);
                        tr[j] -= q * s;
                        let u = (q + half) as u32;
                        for d in 0..bb as usize / 4 {
                            let slot = first[k][j] + d;
                            words[slot / 8] |= ((u >> (4 * d)) & 15) << (4 * (slot % 8));
                        }
                    }
                    let nn = up32(
                        (0..D)
                            .map(|j| tr[j] * tr[j] / sk.w[j] as f64)
                            .sum::<f64>()
                            .sqrt()
                            * (1.0 + 1e-7)
                            + 1e-30,
                    );
                    unsafe {
                        if k == 0 {
                            *pn0.at(p) = nn;
                            std::ptr::copy_nonoverlapping(words.as_ptr(), pp0.at(p * 128), 128)
                        } else {
                            words[63] = nn.to_bits();
                            std::ptr::copy_nonoverlapping(
                                words.as_ptr(),
                                ppr.at((k - 1) * VP * 64 + p * 64),
                                nw,
                            )
                        }
                    }
                }
            }
            let mut g = maxes.lock().unwrap();
            g.0 = g.0.max(ym);
            g.1 = g.1.max(wm);
            g.2 = g.2.max(am);
        });
        let (ymax, wmax, amax) = *maxes.lock().unwrap();
        // ||W_r - A^T Y_r|| <= ||I - BA|| ||W_r|| (+ f64 product error, covered by the 1e-9 slack), also through ymax
        let ceps = (2.0 * eps_inv + 1e-9) * (ymax + wmax);
        let cfg = [
            up32(ymax * (1.0 + 1e-6)),
            up32(amax * (1.0 + 1e-6)),
            up32(ceps),
            0.0,
        ];
        let t_code = t0.elapsed().as_secs_f64();
        let opts = CompileOptions::new();
        opts.set_fast_math_enabled(false); // IEEE ops, no reassociation: the error analysis relies on it
        opts.set_language_version(MTLLanguageVersion::V3_1);
        let lib = dev
            .new_library_with_source(Self::msl(), &opts)
            .unwrap_or_else(|e| panic!("MSL compile: {e}"));
        let mk = |n: &str| {
            let f = lib.get_function(n, None).unwrap();
            dev.new_compute_pipeline_state_with_function(&f).unwrap()
        };
        let (p_s0, p_s1x) = (mk("k_s0"), mk("k_s1x"));
        for (nm, p) in [("k_s0", &p_s0), ("k_s1x", &p_s1x)] {
            assert!(
                p.max_total_threads_per_threadgroup() >= 256,
                "{nm}: max {} threads",
                p.max_total_threads_per_threadgroup()
            )
        }
        let (qs, sb) = match shared {
            Some(s) => s,
            None => (buf(dev, w.qs), buf(dev, w.sb)),
        };
        let st0 = [0x007F_FFFFu32; 16];
        let s = Lmh38 {
            p_rot: mk("k_rot"),
            p_tok: mk("k_tok"),
            p_s0,
            p_s1x,
            p_fin: mk("k_final"),
            p_dense: mk("k_dense"),
            p_logits: mk("k_logits"),
            a: buf(dev, &cal.a16),
            stg: buf(dev, &stg),
            dmap: buf(dev, &dmap),
            pl0: buf(dev, &pl0),
            n0: buf(dev, &n0),
            plr: buf(dev, &plr),
            qs,
            sb,
            orig: buf(dev, &orig),
            cfg: buf(dev, &cfg),
            ps: zbuf(dev, NST * D * 4),
            partial: zbuf(dev, NROT * 16 * 4),
            st: buf(dev, &st0),
            part: zbuf(dev, NTGD.max(NTGR) * 32),
            e0: zbuf(dev, VP * 4),
            tokc: zbuf(dev, 16 * 4),
            mult: zbuf(dev, MSLOT * 4),
            info: String::new(),
        };
        let info = format!("lmh38: V={V} D={D} | stage-0 plane {:.1} MB (+n0 {:.1}), 3 refine planes {:.1} MB each, rotation {:.1} MB, dense {:.1} MB | ymax {ymax:.3} wmax {wmax:.3} amax {amax:.3} |I-BA| {eps_inv:.1e} | built in {:.1}s (inverse {t_inv:.1}s, codes {:.1}s)",
            (VP * 512) as f64 / 1e6, (VP * 4) as f64 / 1e6, (VP * 256) as f64 / 1e6, (D * D * 2) as f64 / 1e6, (V * ROWB) as f64 / 1e6, t0.elapsed().as_secs_f64(), t_code - t_inv);
        Lmh38 { info, ..s }
    }

    fn bind_all(
        &self,
        e: &ComputeCommandEncoderRef,
        x: &BufferRef,
        x_off: u64,
        out: &BufferRef,
        out_off: u64,
    ) {
        let bs: [(u64, &BufferRef, u64); 19] = [
            (0, &self.pl0, 0),
            (1, &self.n0, 0),
            (2, &self.plr, 0),
            (3, &self.qs, 0),
            (4, &self.sb, 0),
            (5, &self.orig, 0),
            (6, &self.dmap, 0),
            (7, &self.ps, 0),
            (8, &self.partial, 0),
            (9, &self.cfg, 0),
            (10, x, x_off),
            (11, &self.st, 0),
            (12, &self.part, 0),
            (13, &self.e0, 0),
            (14, &self.tokc, 0),
            (16, &self.a, 0),
            (17, &self.stg, 0),
            (18, out, out_off),
            (19, &self.mult, 0),
        ];
        for (i, b, o) in bs {
            e.set_buffer(i, Some(b), o)
        }
    }
    fn enc_final(&self, e: &ComputeCommandEncoderRef, np: usize, stats: bool) {
        crate::eng::bar(e); // Q38_CONC: order after the previous dispatch (no-op on serial)
        e.set_compute_pipeline_state(&self.p_fin);
        let v = np as u32 | (stats as u32) << 31;
        e.set_bytes(15, 4, &v as *const u32 as *const std::ffi::c_void);
        e.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(256, 1, 1));
    }
    /// profiling: dispatches 1..=upto of [k_rot, k_tok, k_s0, k_s1x, k_final] (5 = full call)
    pub fn encode_upto(
        &self,
        e: &ComputeCommandEncoderRef,
        x: &BufferRef,
        x_off: u64,
        out: &BufferRef,
        out_off: u64,
        upto: u32,
    ) {
        let t256 = MTLSize::new(256, 1, 1);
        self.bind_all(e, x, x_off, out, out_off);
        crate::eng::bar(e); // Q38_CONC: order after the previous dispatch (no-op on serial)
        e.set_compute_pipeline_state(&self.p_rot);
        e.dispatch_thread_groups(MTLSize::new(NROT as u64, 1, 1), MTLSize::new(128, 1, 1));
        if upto < 2 {
            return;
        }
        crate::eng::bar(e); // Q38_CONC: order after the previous dispatch (no-op on serial)
        e.set_compute_pipeline_state(&self.p_tok);
        e.dispatch_thread_groups(MTLSize::new(1, 1, 1), t256);
        if upto < 3 {
            return;
        }
        crate::eng::bar(e); // Q38_CONC: order after the previous dispatch (no-op on serial)
        e.set_compute_pipeline_state(&self.p_s0);
        e.dispatch_thread_groups(MTLSize::new(NTG0 as u64, 1, 1), t256);
        if upto < 4 {
            return;
        }
        crate::eng::bar(e); // Q38_CONC: order after the previous dispatch (no-op on serial)
        e.set_compute_pipeline_state(&self.p_s1x);
        e.dispatch_thread_groups(MTLSize::new(NTGR as u64, 1, 1), t256);
        if upto < 5 {
            return;
        }
        self.enc_final(e, NTGR, true);
    }
    /// argmax row (u32, original vocabulary id) of the lm_head for the f32 hidden state x[2560] at `x_off` -> `out` at
    /// `out_off`. 5 dispatches, fixed grids, no CPU sync. `x_off` must be a multiple of 16 (x is read as float4).
    /// Overwrites buffer bindings 0..19 of `e`. Scratch is per instance: calls of one instance must execute in encode order.
    pub fn encode(
        &self,
        e: &ComputeCommandEncoderRef,
        x: &BufferRef,
        x_off: u64,
        out: &BufferRef,
        out_off: u64,
    ) {
        self.encode_upto(e, x, x_off, out, out_off, 5)
    }
    /// dense reference: every row through the same `affrow`, argmax (ties -> lowest row). 2 dispatches.
    pub fn encode_dense(
        &self,
        e: &ComputeCommandEncoderRef,
        x: &BufferRef,
        x_off: u64,
        out: &BufferRef,
        out_off: u64,
    ) {
        self.bind_all(e, x, x_off, out, out_off);
        crate::eng::bar(e); // Q38_CONC: order after the previous dispatch (no-op on serial)
        e.set_compute_pipeline_state(&self.p_dense);
        e.dispatch_thread_groups(MTLSize::new(NTGD as u64, 1, 1), MTLSize::new(256, 1, 1));
        self.enc_final(e, NTGD, false);
    }
    /// dense logits (original row order) into `lg` (V floats)
    pub fn encode_logits(
        &self,
        e: &ComputeCommandEncoderRef,
        x: &BufferRef,
        x_off: u64,
        lg: &BufferRef,
    ) {
        self.bind_all(e, x, x_off, lg, 0);
        crate::eng::bar(e); // Q38_CONC: order after the previous dispatch (no-op on serial)
        e.set_compute_pipeline_state(&self.p_logits);
        e.set_buffer(12, Some(lg), 0);
        e.dispatch_thread_groups(MTLSize::new(NTGD as u64, 1, 1), MTLSize::new(256, 1, 1));
    }
    /// per-token constants of the last call: tokc [K0..3, X0..3, C0..3]
    pub fn tokc(&self) -> [f32; 12] {
        let p = self.tokc.contents() as *const f32;
        let mut o = [0f32; 12];
        for i in 0..12 {
            o[i] = unsafe { *p.add(i) }
        }
        o
    }
    pub fn l_value(&self) -> f32 {
        let u = unsafe { *(self.st.contents() as *const u32) };
        f32::from_bits(if u >> 31 != 0 { u & 0x7FFF_FFFF } else { !u })
    }
    /// cumulative survivor counters [stage-1 in, stage-2 in, stage-3 in, exact] since the last reset
    pub fn stats(&self) -> [u32; 4] {
        let p = self.st.contents() as *const u32;
        unsafe { [*p.add(8), *p.add(9), *p.add(10), *p.add(11)] }
    }
    pub fn reset_stats(&self) {
        let p = self.st.contents() as *mut u32;
        unsafe {
            for i in 8..16 {
                *p.add(i) = 0
            }
        }
    }
    /// bytes a call reads: rotation + stage-0 plane + n0 + e0 (write+read) + 256 B per survivor record + exact rows
    pub fn bytes_model(s: [f64; 4]) -> f64 {
        (D * D * 2 + VP * (512 + 4 + 8)) as f64 + (s[0] + s[1] + s[2]) * 256.0 + s[3] * ROWB as f64
    }
}
