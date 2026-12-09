use super::*;

pub struct PGemv {
    pipes: Vec<((Fmt, usize, usize), Pipeline)>,
    pub opts: POpts,
    pub ext: Ext,
}
impl PGemv {
    pub fn new(
        d: &Device,
        fmts: &[Fmt],
        ks: &[usize],
        ms: &[usize],
        o: POpts,
    ) -> Result<PGemv, String> {
        Self::build(d, fmts, ks, ms, o, None)
    }
    /// explicit extensions (suffixed names)
    pub fn new_e(
        d: &Device,
        fmts: &[Fmt],
        ks: &[usize],
        ms: &[usize],
        o: POpts,
        e: Ext,
    ) -> Result<PGemv, String> {
        Self::build(d, fmts, ks, ms, o, Some(e))
    }
    fn build(
        d: &Device,
        fmts: &[Fmt],
        ks: &[usize],
        ms: &[usize],
        o: POpts,
        e: Option<Ext>,
    ) -> Result<PGemv, String> {
        let mut src = crate::metalkern::gemv::PRELUDE.to_string();
        let mut keys = vec![];
        for &f in fmts {
            for &k in ks {
                for &m in ms {
                    match e {
                        None => {
                            src += &msl_body(f, k, m, &o);
                            src += &msl_kernel(f, k, m, &o);
                        }
                        Some(e) => {
                            src += &msl_body_e(f, k, m, &o, e);
                            src += &msl_kernel_e(f, k, m, &o, e);
                        }
                    }
                    keys.push((f, k, m));
                }
            }
        }
        let lib = d.library(&src)?;
        let mut pipes = vec![];
        for key in keys {
            let kn = match e {
                None => kernel_name(key.0, key.1, key.2, &o),
                Some(e) => kernel_name_e(key.0, key.1, key.2, &o, e),
            };
            pipes.push((key, d.pipeline(&lib, &kn)?));
        }
        Ok(PGemv {
            pipes,
            opts: o,
            ext: e.unwrap_or_default(),
        })
    }
    /// maxTotalThreadsPerThreadgroup of the pipeline for (fmt, K, M) (drops below 1024 under register pressure)
    pub fn max_threads(&self, f: Fmt, k: usize, m: usize) -> usize {
        self.pipes
            .iter()
            .find(|p| p.0 == (f, k, m))
            .expect("not compiled")
            .1
            .max_threads()
    }
    pub fn encode(
        &self,
        c: &mut Cmd,
        w: &Weights,
        x: &Buffer,
        xoff: usize,
        y: &Buffer,
        yoff: usize,
        m: usize,
    ) {
        let p = &self
            .pipes
            .iter()
            .find(|p| p.0 == (w.fmt, w.k, m))
            .expect("not compiled")
            .1;
        let per = self.opts.rows * (32 / self.ext.lanes);
        assert!(
            w.rows % per == 0,
            "rows {} not a multiple of R*S = {per}",
            w.rows
        );
        let nrg = w.rows / per;
        let tgs = if self.opts.tgs == 0 {
            nrg.div_ceil(self.opts.simds)
        } else {
            self.opts.tgs.min(nrg.div_ceil(self.opts.simds))
        };
        let rows = w.rows as u32;
        c.pipeline(p)
            .buf(0, &w.buf, w.off_qs)
            .buf(1, &w.buf, w.off_d)
            .buf(2, &w.buf, w.off_cb)
            .buf(3, x, xoff)
            .buf(4, y, yoff)
            .bytes(5, &rows)
            .dispatch(sz(tgs, 1, 1), sz(32 * self.opts.simds, 1, 1));
    }
}

/// MSL source of just the inline bodies (no kernels) for (fmt, K, M) combinations, for inclusion in a
/// megakernel's source. Call as  `<body_name>(qs, dsc, cb, x, y, rows, sgid, nsg, lane, lut_slice)`
/// where lut_slice = 16*R floats of threadgroup memory owned by the calling simdgroup (unused unless Q4L).
pub fn bodies_source(fmts: &[Fmt], ks: &[usize], ms: &[usize], o: &POpts) -> String {
    bodies_source_e(fmts, ks, ms, o, Ext::default())
}
/// bodies with extensions (`msl_body_e`); lut_slice = 16*R*(32/lanes) floats
pub fn bodies_source_e(fmts: &[Fmt], ks: &[usize], ms: &[usize], o: &POpts, e: Ext) -> String {
    let mut s = String::new();
    for &f in fmts {
        for &k in ks {
            for &m in ms {
                s += &msl_body_e(f, k, m, o, e);
            }
        }
    }
    s
}

#[cfg(test)]
mod contract {
    //! thread 1's mega2.rs rewrites the body source by text; keep these stable (or tell thread 1).
    use super::*;
    #[test]
    fn body_contract() {
        for f in [Fmt::Q8_0, Fmt::Q4_0, Fmt::Q4L] {
            for (k, r, ahead) in [(896usize, 1usize, true), (896, 2, false), (4864, 4, true)] {
                let o = POpts {
                    rows: r,
                    ahead,
                    simds: 8,
                    tgs: 80,
                };
                let src = msl_body(f, k, 1, &o);
                let name = body_name(f, k, 1, &o);
                assert!(src.contains(&format!("inline void {name}(device const uchar* qs, device const half* dsc, device const char* cb, device const float* x, device float* y,\n    uint rows, uint sgid, uint nsg, uint lane, threadgroup float* lut) {{")), "signature {name}");
                for i in 0..r {
                    assert!(src.contains(&format!("{{ float v = simd_sum(a{i}_0); if (lane == 0) y[0 * rows + g * R + {i}] = v; }}")), "store line {name} row {i}");
                }
            }
        }
    }
    #[test]
    fn m2_contract() {
        // spec-decoding bodies: M = 2 at K = 896 / 1024 / 768 / 1216 keep the signature and the t = 0, 1 store lines
        for f in [Fmt::Q8_0, Fmt::Q4_0, Fmt::Q4L] {
            for k in [896usize, 1024, 768, 1216] {
                for r in [1usize, 2, 4] {
                    let o = POpts {
                        rows: r,
                        ahead: false,
                        simds: 1,
                        tgs: 0,
                    };
                    let src = msl_body(f, k, 2, &o);
                    assert!(src.contains(&format!("inline void {}(device const uchar* qs, device const half* dsc, device const char* cb, device const float* x, device float* y,", body_name(f, k, 2, &o))));
                    assert!(src.contains("  uint nrg = rows / R;\n") && src.ends_with("  }\n}\n"));
                    for i in 0..r {
                        for t in 0..2 {
                            assert!(src.contains(&format!("    {{ float v = simd_sum(a{i}_{t}); if (lane == 0) y[{t} * rows + g * R + {i}] = v; }}")));
                        }
                    }
                }
            }
        }
    }
    #[test]
    fn pf_contract() {
        for f in [Fmt::Q8_0, Fmt::Q4_0, Fmt::Q4L] {
            for k in [896usize, 1024, 768, 1216] {
                for m in [1usize, 2] {
                    for r in [1usize, 2, 4] {
                        let o = POpts {
                            rows: r,
                            ahead: false,
                            simds: 1,
                            tgs: 0,
                        };
                        let n = body_name(f, k, m, &o);
                        let src = msl_body_pf(f, k, m, &o);
                        assert!(src.contains(&format!("struct {n}_pft {{")));
                        assert!(src.contains(&format!("inline void {n}_run(device const uchar* qs, device const half* dsc, device const char* cb, device const float* x, device float* y,\n    uint rows, uint sgid, uint nsg, uint lane, threadgroup float* lut, thread const {n}_pft& pf) {{")));
                        assert!(src.contains(&format!("inline void {n}_prefetch(device const uchar* qs, device const half* dsc, uint rows, uint sgid, uint lane, thread {n}_pft& pf) {{")));
                        assert!(src.contains("  uint nrg = rows / R;\n"));
                        for i in 0..r {
                            for t in 0..m {
                                assert!(src.contains(&format!("    {{ float v = simd_sum(a{i}_{t}); if (lane == 0) y[{t} * rows + g * R + {i}] = v; }}")));
                            }
                        }
                    }
                }
            }
        }
    }
    #[test]
    fn dyn_contract() {
        for f in [Fmt::Q8_0, Fmt::Q4_0, Fmt::Q4L] {
            for k in [896usize, 1024, 768, 1216] {
                for m in [1usize, 2] {
                    for r in [1usize, 2, 4] {
                        let o = POpts {
                            rows: r,
                            ahead: false,
                            simds: 1,
                            tgs: 0,
                        };
                        let n = body_name(f, k, m, &o);
                        let src = msl_body_dyn(f, k, m, &o);
                        assert!(src.contains(&format!("inline void {n}_dyn(device const uchar* qs, device const half* dsc, device const char* cb, device const float* x, device float* y,\n    uint rows, uint sgid, uint nsg, uint lane, threadgroup float* lut, device atomic_uint* ctr) {{")));
                        assert!(
                            src.contains("  uint nrg = rows / R;\n") && src.ends_with("  }\n}\n")
                        );
                        for i in 0..r {
                            for t in 0..m {
                                assert!(src.contains(&format!("    {{ float v = simd_sum(a{i}_{t}); if (lane == 0) y[{t} * rows + g * R + {i}] = v; }}")));
                            }
                        }
                    }
                }
            }
        }
    }
    #[test]
    fn lane_store_line() {
        let o = POpts {
            rows: 2,
            ahead: false,
            simds: 8,
            tgs: 80,
        };
        let src = msl_body_e(
            Fmt::Q4_0,
            896,
            2,
            &o,
            Ext {
                lanes: 4,
                xres: false,
            },
        );
        assert!(src.contains("    { float v = a1_1; v += simd_shuffle_xor(v, 2); v += simd_shuffle_xor(v, 1); if (sub == 0) y[1 * rows + rg * R + 1] = v; }"), "{src}");
    }
}
