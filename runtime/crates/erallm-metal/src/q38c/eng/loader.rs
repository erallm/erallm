use super::*;

impl<'a> Loader<'a> {
    pub fn new(st: &'a Store) -> Loader<'a> {
        if is_stq_store(st) {
            set_stq_on(true);
        }
        let files = st.files.iter().map(|p| nocache_open(p)).collect();
        let opn = |d: String| {
            let o = Store::open_staged(std::path::Path::new(&d));
            let f = o.files.iter().map(|p| nocache_open(p)).collect();
            (o, f)
        };
        let ov = dense4_dir().map(opn);
        // R74 Q38_MOE_MIX: the per-layer / per-projection mixed expert overlay (moe_frt::mix_store) instead of a Q38_DENSE3 dir
        let ov3 = match crate::moe_frt::moe_mix() {
            Some(m) => {
                assert!(
                    std::env::var("Q38_DENSE3").is_err(),
                    "Q38_MOE_MIX and Q38_DENSE3 are exclusive"
                );
                let o = crate::moe_frt::mix_store(m, None);
                let f = o.files.iter().map(|p| nocache_open(p)).collect();
                Some((o, f))
            }
            None => std::env::var("Q38_DENSE3").ok().map(opn),
        };
        Loader { st, files, ov, ov3 }
    }
    /// (store, its files) holding tensor `name`: the overlay first
    pub(super) fn src(&self, name: &str) -> (&Store, &[std::fs::File]) {
        if !ov_layer_ok(name) {
            return (self.st, &self.files);
        }
        // R71: an overlay's BF16 router (E8P5 layer files) never shadows the checkpoint's 8-bit mlp.gate (Loader::rtr16)
        if name.ends_with("mlp.gate.weight")
            && self
                .ov3
                .as_ref()
                .is_some_and(|(o, _)| o.t.get(name).is_some_and(|i| i.dtype == "BF16"))
        {
            return (self.st, &self.files);
        }
        if let Some((o, f)) = &self.ov {
            if o.t.contains_key(name) {
                return (o, f);
            }
        }
        if let Some((o, f)) = &self.ov3 {
            if o.t.contains_key(name) {
                return (o, f);
            }
        }
        (self.st, &self.files)
    }
    /// matrix `p` has a route-A 3-bit export
    pub(crate) fn has3(&self, p: &str) -> bool {
        ov_layer_ok(p)
            && self
                .ov3
                .as_ref()
                .map(|(o, _)| {
                    ["p3", "p4", "p5", "s4p"]
                        .iter()
                        .any(|s| o.t.contains_key(&format!("{p}.{s}")))
                })
                .unwrap_or(false)
    }
    /// route-A matrix: row-concatenation of the parts' FRT planes [3][K/32][n_i] -> [3][K/32][N], d [K/gs][n_i] -> [K/gs][N]
    pub(crate) fn mat3(&self, a: &mut Arena, parts: &[String]) -> M {
        let ov = &self.ov3.as_ref().unwrap().0;
        let p4 = ov.t.contains_key(&format!("{}.p4", parts[0]));
        let (pn, dn, np, dsz) = if p4 {
            ("p4", "s4", 4usize, 4usize)
        } else {
            ("p3", "d3", 3, 2)
        };
        let infos: Vec<(Vec<usize>, Vec<usize>)> = parts
            .iter()
            .map(|p| {
                (
                    self.info(&format!("{p}.{pn}")).shape.clone(),
                    self.info(&format!("{p}.{dn}")).shape.clone(),
                )
            })
            .collect();
        let (nc, ng) = (infos[0].0[1], infos[0].1[0]);
        assert!(
            infos
                .iter()
                .all(|(ps, ds)| ps[0] == np && ps[1] == nc && ds[0] == ng && ds[1] == ps[2]),
            "{parts:?}"
        );
        let k = nc * 32;
        let nr: usize = infos.iter().map(|i| i.0[2]).sum();
        // FRT4a: rows padded to a multiple of 128 (zero planes / s = b = 0 -> y = 0 on the pad rows, never read) so that
        // every site gets >= 2 row groups per table (gin 16480 = 32 * 515 otherwise forces rg = 1)
        // (only rows that are not a multiple of 64: the K-slice-partial consumers (hc_mid: 320, sum_write: 2560) need N exact)
        let n = if p4 && nr % 64 != 0 {
            nr.div_ceil(128) * 128
        } else {
            nr
        };
        let (qo, qd) = a.alloc(np * nc * n * 4);
        let qd_ptr = qd.as_mut_ptr();
        let qd_len = qd.len();
        let (so, sd) = a.alloc(ng * n * dsz);
        // SAFETY: `qo` and `so` are disjoint 256B-aligned regions within `Arena`'s buffer.
        let qd = unsafe { std::slice::from_raw_parts_mut(qd_ptr, qd_len) };
        let mut r0 = 0;
        for (p, (ps, _)) in parts.iter().zip(&infos) {
            let nr = ps[2];
            let (q, d) = (
                self.read(&format!("{p}.{pn}")),
                self.read(&format!("{p}.{dn}")),
            );
            for bc in 0..np * nc {
                let dst0 = (bc * n + r0) * 4;
                let src0 = bc * nr * 4;
                qd[dst0..dst0 + nr * 4].copy_from_slice(&q[src0..src0 + nr * 4]);
            }
            for g in 0..ng {
                sd[(g * n + r0) * dsz..(g * n + r0 + nr) * dsz]
                    .copy_from_slice(&d[g * nr * dsz..(g + 1) * nr * dsz]);
            }
            r0 += nr;
        }
        for bc in 0..np * nc {
            qd[(bc * n + r0) * 4..(bc + 1) * n * 4].fill(0);
        }
        for g in 0..ng {
            sd[(g * n + r0) * dsz..(g + 1) * n * dsz].fill(0);
        }
        if p4 {
            return M {
                q: qo,
                sb: so,
                n,
                k,
                bits: 4,
                gs: k / ng,
                sg: so,
                fr: true,
            };
        }
        let sn = format!("__sign_{k}");
        let (go, gd) = a.alloc(k * 4);
        self.read_into(&sn, gd);
        let xb = self.read(&format!("__xf_{k}"));
        assert_eq!(
            i32::from_le_bytes(xb[..4].try_into().unwrap()) as usize,
            crate::frt::cfg_for(k, n, 3).hb,
            "Hadamard block of K = {k}"
        );
        M {
            q: qo,
            sb: so,
            n,
            k,
            bits: 3,
            gs: k / ng,
            sg: go,
            fr: true,
        }
    }
    /// bytes of the Q38_DENSE3 overlay tensors under prefix `p` (arena capacity when the checkpoint lacks the replaced tensors)
    pub(crate) fn ov3_bytes(&self, p: &str) -> usize {
        if !ov_layer_ok(p) {
            return 0;
        }
        self.ov3
            .as_ref()
            .map(|(o, _)| {
                o.t.iter()
                    .filter(|(k, _)| k.starts_with(p))
                    .map(|(_, i)| i.end - i.start + 256)
                    .sum()
            })
            .unwrap_or(0)
    }
    /// bytes of the overlay's dense 3-bit tensors under prefix `p` (outside `skip`) whose checkpoint matrix is absent
    /// (streaming exports ship no 8-bit original), plus one sign vector (<= 10240 f32) per such matrix
    pub(crate) fn ov3_orphan_bytes(&self, p: &str, skip: &str) -> usize {
        if !ov_layer_ok(p) {
            return 0;
        }
        self.ov3
            .as_ref()
            .map(|(o, _)| {
                o.t.iter()
                    .filter(|(k, _)| k.starts_with(p) && !k.starts_with(skip))
                    .filter_map(|(k, i)| {
                        let base = k
                            .strip_suffix(".p3")
                            .or_else(|| k.strip_suffix(".d3"))
                            .or_else(|| k.strip_suffix(".sc"))
                            .or_else(|| k.strip_suffix(".p4"))
                            .or_else(|| k.strip_suffix(".s4"))
                            .or_else(|| k.strip_suffix(".p5"))
                            .or_else(|| k.strip_suffix(".s4p"))?;
                        if self.st.t.contains_key(&format!("{base}.weight")) {
                            return None;
                        }
                        Some(
                            i.end - i.start
                                + 256
                                + if k.ends_with(".p3") {
                                    10240 * 4 + 256
                                } else {
                                    0
                                },
                        )
                    })
                    .sum()
            })
            .unwrap_or(0)
    }
    /// bytes of overlay (`Q38_DENSE4` or non-FRT `Q38_DENSE3`) tensors under prefix `p` (outside
    /// `skip`) absent from the base store, covering overlay-supplied tensors such as PLE projections.
    pub(crate) fn ov_orphan_bytes(&self, p: &str, skip: &str) -> usize {
        if !ov_layer_ok(p) {
            return 0;
        }
        let ov_sum: usize = self
            .ov
            .as_ref()
            .map(|(o, _)| {
                o.t.iter()
                    .filter(|(k, _)| {
                        k.starts_with(p) && !k.starts_with(skip) && !self.st.t.contains_key(*k)
                    })
                    .map(|(_, i)| i.end - i.start + 256)
                    .sum()
            })
            .unwrap_or(0);
        let ov3_sum: usize = self
            .ov3
            .as_ref()
            .map(|(o, _)| {
                o.t.iter()
                    .filter(|(k, _)| {
                        k.starts_with(p)
                            && !k.starts_with(skip)
                            && !self.st.t.contains_key(*k)
                            && !self
                                .ov
                                .as_ref()
                                .is_some_and(|(o4, _)| o4.t.contains_key(*k))
                            && ![".p3", ".d3", ".sc", ".p4", ".s4", ".p5", ".s4p"]
                                .iter()
                                .any(|suf| k.ends_with(suf))
                    })
                    .map(|(_, i)| i.end - i.start + 256)
                    .sum()
            })
            .unwrap_or(0);
        ov_sum + ov3_sum
    }
    /// R71 BF16 router source of tensor `name` ({p}mlp.gate.weight). Q38_RTR_BF16: 0 = the 8-bit router; unset = BF16 when the
    /// expert overlay (E8P5 layer files) or the checkpoint holds a BF16 [NE, 2560] gate (the checkpoint case: a router file
    /// whose names collide with the 8-bit gate); 1 = BF16 required on every main layer
    pub(crate) fn rtr16_src(&self, name: &str) -> Option<(&Store, &[std::fs::File], String)> {
        let mode = std::env::var("Q38_RTR_BF16").unwrap_or_default();
        if mode == "0" {
            return None;
        }
        // the BF16 copy under `name` itself (cross-shard duplicates are rejected by st::try_resolve)
        let bf = |o: &Store| {
            o.t.get(name)
                .is_some_and(|i| i.dtype == "BF16")
                .then(|| name.to_string())
        };
        let r = match &self.ov3 {
            Some((o, f)) if ov_layer_ok(name) && bf(o).is_some() => {
                Some((o, &f[..], bf(o).unwrap()))
            }
            _ => bf(self.st).map(|k| (self.st, &self.files[..], k)),
        };
        assert!(
            !(mode == "1" && r.is_none() && name.contains("model.layers.")),
            "Q38_RTR_BF16=1: no BF16 {name}"
        );
        r
    }
    pub(crate) fn rtr16_bytes(&self, name: &str) -> usize {
        self.rtr16_src(name)
            .map(|(s, _, k)| {
                let i = s.info(&k);
                i.end - i.start + 256
            })
            .unwrap_or(0)
    }
    /// the BF16 router [NE][D] as is (k_rtr_bf16 / k_rtr_bf16_topk_m{w})
    pub(crate) fn rtr16(&self, a: &mut Arena, name: &str) -> Option<M> {
        let cfg = crate::model_cfg::global_cfg();
        let (st, files, key) = self.rtr16_src(name)?;
        let base = key.strip_suffix(".weight").unwrap_or(&key);
        Self::assert_single_tensor_family_in(st, base);
        assert!(
            !st.t.contains_key(&format!("{base}.scales"))
                && !st.t.contains_key(&format!("{base}.biases")),
            "{name}: BF16 router conflicts with affine .scales/.biases in the selected store"
        );
        let i = st.info(&key);
        assert!(
            i.shape == [ne(), cfg.d],
            "{name}: BF16 [{}, {}] expected, got {:?}",
            ne(),
            cfg.d,
            i.shape
        );
        let want_bytes = ne()
            .checked_mul(cfg.d)
            .and_then(|e| e.checked_mul(2))
            .expect("BF16 router byte size overflow");
        let got_bytes = i.end.checked_sub(i.start).unwrap_or(usize::MAX);
        assert_eq!(
            got_bytes, want_bytes,
            "{name}: BF16 router payload {got_bytes} bytes, expected {want_bytes}"
        );
        let (o, d) = a.alloc(want_bytes);
        files[i.file].read_exact_at(d, i.start as u64).unwrap();
        Some(M {
            q: o,
            sb: 0,
            n: ne(),
            k: cfg.d,
            bits: 16,
            gs: 0,
            sg: 0,
            fr: false,
        })
    }
    /// Step 2: the routed experts of main-layer mlp prefix `m` have an FRT3 export (moe_frt::gen_egu_f3 contract)
    pub(crate) fn has_moe3(&self, m: &str) -> bool {
        m.contains("model.layers.") && self.has3(&format!("{m}switch_mlp.gate_proj"))
    }
    /// R74: the (egu, ed) formats of main-layer mlp prefix `m`'s overlay experts: the plane tensor present (.p3 / .p4 / .p5) and
    /// .sc (E8P family) vs .d3 (FRT3); gate and up must agree. Without Q38_MOE_MIX both must equal the process format
    /// (moe_frt::f3_fmt, the compiled kernels)
    pub(crate) fn moe3_fmt(&self, m: &str) -> (crate::moe_frt::F3, crate::moe_frt::F3) {
        use crate::moe_frt::F3;
        let ov = &self.ov3.as_ref().unwrap().0;
        let of = |p: &str| -> F3 {
            // R76: .s4p = S4D_14b (14), variant per moe_frt::s4d_fmt
            let ps: Vec<usize> = [3usize, 4, 5, 14]
                .into_iter()
                .filter(|&n| {
                    ov.t.contains_key(&if n == 14 {
                        format!("{p}.s4p")
                    } else {
                        format!("{p}.p{n}")
                    })
                })
                .collect();
            assert!(
                ps.len() == 1,
                "{p}: plane tensors {ps:?} (exactly one of .p3 / .p4 / .p5 / .s4p)"
            );
            let sc = ov.t.contains_key(&format!("{p}.sc"));
            assert!(
                sc || ov.t.contains_key(&format!("{p}.d3")),
                "{p}: no .sc / .d3"
            );
            match (ps[0], sc) {
                (3, false) => F3::Frt3,
                (3, true) => F3::E8p,
                (14, true) => crate::moe_frt::s4d_fmt(),
                (n, true) => F3::Zn(n),
                (n, false) => panic!("{p}: {n} planes with .d3"),
            }
        };
        let (fg, fu, fd) = (
            of(&format!("{m}switch_mlp.gate_proj")),
            of(&format!("{m}switch_mlp.up_proj")),
            of(&format!("{m}switch_mlp.down_proj")),
        );
        assert_eq!(fg, fu, "{m}: gate / up formats differ");
        if crate::moe_frt::moe_mix().is_none() {
            let pf = crate::moe_frt::f3_fmt();
            assert!(fg == pf && fd == pf, "{m}: experts egu {fg:?} / ed {fd:?} but the f3 kernels were compiled for {pf:?} (Q38_E8P / Q38_E8P4 / Q38_E8P5; mixed layers: Q38_MOE_MIX)");
        } else {
            assert!(
                fg != F3::Frt3 && fd != F3::Frt3,
                "{m}: Q38_MOE_MIX: E8P v3 / E8P4 / E8P5 exports only"
            );
        }
        (fg, fd)
    }
    /// Step 2 FRT3 experts: (egu, ed). Overlay tensors per layer (E = num_experts):
    ///   switch_mlp.{gate,up}_proj.p3 u32 [E][3][80][640], .d3 f16 [E][20][640]; switch_mlp.down_proj.p3 u32 [E][3][20][2560], .d3 f16 [E][5][2560];
    ///   shared __sign_2560 / __sign_640 f32, __xf_2560 / __xf_640 i32 = 128. egu = per expert [gate | up] rows (1280)
    pub(crate) fn moe3(&self, a: &mut Arena, m: &str, ne: usize) -> (M, M) {
        let (g, u, d) = (
            format!("{m}switch_mlp.gate_proj"),
            format!("{m}switch_mlp.up_proj"),
            format!("{m}switch_mlp.down_proj"),
        );
        // E8P v3 (.sc: w' = sc (u + off)) vs FRT3 (.d3: w' = 36 d3 (code - 3.5)): same planes / scale layout, kernels per moe_frt::e8p_on
        // R71 E8P5: .p5 (5 planes) + .sc, same scale layout (moe_frt::e8p5_on)
        // R74: per projection (egu = gate + up, ed = down) its own format (Loader::moe3_fmt; one format per process unless Q38_MOE_MIX)
        let (fg, fd) = self.moe3_fmt(m);
        println!(
            "moe3 {m}: egu {:?} (.{} .{}), ed {:?} (.{} .{})",
            fg,
            fg.pn(),
            fg.sx(),
            fd,
            fd.pn(),
            fd.sx()
        );
        let chk = |p: &str, k: usize, n: usize, f: crate::moe_frt::F3| {
            let (pn, sx) = (f.pn(), f.sx());
            let (pi, di) = (
                self.info(&format!("{p}.{pn}")),
                self.info(&format!("{p}.{sx}")),
            );
            // R76 S4D: .s4p U32 [E][K * 7 / 64][N]; bit-plane formats U32 [E][np][K / 32][N]
            let want: Vec<usize> = if f.is_s4d() {
                vec![ne, f.rows(k / 32), n]
            } else {
                vec![ne, f.np(), k / 32, n]
            };
            assert!(
                pi.dtype == "U32" && pi.shape == want,
                "{p}.{pn}: U32 {want:?} expected, got {} {:?}",
                pi.dtype,
                pi.shape
            );
            assert!(
                di.dtype == "F16" && di.shape == [ne, k / 128, n],
                "{p}.{sx}: F16 [{ne}, {}, {n}] expected, got {} {:?}",
                k / 128,
                di.dtype,
                di.shape
            );
        };
        chk(&g, 2560, 640, fg);
        chk(&u, 2560, 640, fg);
        chk(&d, 640, 2560, fd);
        // the sign vector; R76 S4D: its LUT right after it (offset sg + 4 K: K * 4 is a multiple of the 256 B arena alignment)
        let sign = |a: &mut Arena, k: usize, f: crate::moe_frt::F3| {
            let (go, gd) = a.alloc(k * 4);
            self.read_into(&format!("__sign_{k}"), gd);
            let xb = self.read(&format!("__xf_{k}"));
            assert_eq!(
                i32::from_le_bytes(xb[..4].try_into().unwrap()),
                128,
                "__xf_{k}: Hadamard block 128"
            );
            if let Some((ln, le)) = f.lut() {
                assert_eq!(self.bytes_of(ln), le * 8, "{ln}: {le} half4");
                let (lo, ldst) = a.alloc(le * 8);
                assert_eq!(lo, go + 4 * k as u64, "S4D LUT offset");
                self.read_into(ln, ldst);
            }
            go
        };
        // egu: per expert, plane b, chunk c: [gate 640 | up 640] u32; d3 per group: [gate 640 | up 640] f16
        // (R76 S4D: per section of F3::sections, IL rows = [gate 1280 | up 1280] u32 = uint2 [gate 640 | up 640])
        let (nc, ng, r) = (80usize, 20usize, 640usize);
        let (rows, pn, sx) = (fg.rows(nc), fg.pn(), fg.sx());
        let (qo, qd) = a.alloc(ne * rows * 2 * r * 4);
        let qd =
            unsafe { std::slice::from_raw_parts_mut(qd.as_mut_ptr() as *mut u32, qd.len() / 4) };
        let (so, sd) = a.alloc(ne * ng * 2 * r * 2);
        let sd = unsafe { std::slice::from_raw_parts_mut(sd.as_mut_ptr(), sd.len()) };
        let (pe, de) = (rows * r * 4, ng * r * 2); // bytes of one expert's p3 / d3 in the gate / up exports
        let mut w = vec![0u32; pe / 4];
        let mut buf = vec![0u8; de];
        for (pi, p) in [&g, &u].iter().enumerate() {
            for e in 0..ne {
                self.read_at(&format!("{p}.{pn}"), e * pe, unsafe {
                    std::slice::from_raw_parts_mut(w.as_mut_ptr() as *mut u8, pe)
                });
                crate::moe_frt::f3_cat_expert(
                    fg,
                    nc,
                    &w,
                    &mut qd[e * rows * 2 * r..(e + 1) * rows * 2 * r],
                    r,
                    2 * r,
                    pi,
                );
                self.read_at(&format!("{p}.{sx}"), e * de, &mut buf[..de]);
                for gi in 0..ng {
                    let dst = ((e * ng + gi) * 2 * r + pi * r) * 2;
                    sd[dst..dst + r * 2].copy_from_slice(&buf[gi * r * 2..(gi + 1) * r * 2]);
                }
            }
        }
        let g0 = sign(a, 2560, fg);
        let egu = M {
            q: qo,
            sb: so,
            n: ne * 1280,
            k: 2560,
            bits: 3,
            gs: 128,
            sg: g0,
            fr: true,
        };
        // ed: the export layout as is
        let (pn, sx) = (fd.pn(), fd.sx());
        let (qo, qd) = a.alloc(self.bytes_of(&format!("{d}.{pn}")));
        self.read_into(&format!("{d}.{pn}"), qd);
        let (so, sd) = a.alloc(self.bytes_of(&format!("{d}.{sx}")));
        self.read_into(&format!("{d}.{sx}"), sd);
        let g1 = sign(a, 640, fd);
        (
            egu,
            M {
                q: qo,
                sb: so,
                n: ne * 2560,
                k: 640,
                bits: 3,
                gs: 128,
                sg: g1,
                fr: true,
            },
        )
    }
    /// bytes off..off + dst.len() of tensor `name`
    pub(super) fn read_at(&self, name: &str, off: usize, dst: &mut [u8]) {
        let (st, files) = self.src(name);
        let i = st.info(name);
        assert!(
            off + dst.len() <= i.end - i.start,
            "{name}: read past the end"
        );
        files[i.file]
            .read_exact_at(dst, (i.start + off) as u64)
            .unwrap();
    }
}
