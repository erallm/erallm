use super::*;

impl<'a> Loader<'a> {
    /// route A when every part has a 3-bit export, else the 8/4-bit matrix
    pub(crate) fn mat_any(&self, a: &mut Arena, parts: &[String], kslice: Option<usize>) -> M {
        if parts.iter().all(|p| self.has3(p)) {
            return self.mat3(a, parts);
        }
        assert!(
            !parts.iter().any(|p| self.has3(p)),
            "{parts:?}: mixed 3-bit / 8-bit parts"
        );
        self.mat(a, parts, false, kslice)
    }
    pub(super) fn info(&self, name: &str) -> &crate::st::TInfo {
        self.src(name).0.info(name)
    }
    pub(super) fn read_into(&self, name: &str, dst: &mut [u8]) {
        let (st, files) = self.src(name);
        let i = st.info(name);
        assert_eq!(dst.len(), i.end - i.start, "{name}");
        files[i.file].read_exact_at(dst, i.start as u64).unwrap();
    }
    pub(super) fn read(&self, name: &str) -> Vec<u8> {
        let i = self.info(name);
        let mut v = vec![0u8; i.end - i.start];
        self.read_into(name, &mut v);
        v
    }
    pub(crate) fn bytes_of(&self, name: &str) -> usize {
        let i = self.info(name);
        i.end - i.start
    }
    /// trellis-w15 STQ dense matrix presence (`{base}.trellis` in checkpoint store).
    pub(crate) fn has_stq(&self, base: &str) -> bool {
        self.st.t.contains_key(&format!("{base}.trellis"))
    }
    /// trellis-w15 STQ routed MoE presence (grouped `.g0.trellis` on 48L or ungrouped `.trellis` on MTP-0).
    pub(crate) fn has_stq_moe(&self, mlp_pfx: &str) -> bool {
        self.st
            .t
            .contains_key(&format!("{mlp_pfx}switch_mlp.gate_proj.g0.trellis"))
            || self
                .st
                .t
                .contains_key(&format!("{mlp_pfx}switch_mlp.gate_proj.trellis"))
    }
    /// Load a dense trellis-w15 STQ matrix (`{base}.{trellis,suh,svh}`) directly via `F_NOCACHE` pread into `Arena`.
    /// Validates implemented rate tier (`K6 n=96`), exact tile dimensions matching `expected_kn`, and exact safetensors payload lengths.
    pub(crate) fn stq_mat(&self, a: &mut Arena, base: &str, expected_kn: (usize, usize)) -> StqM {
        let (tn, un, vn) = (
            format!("{base}.trellis"),
            format!("{base}.suh"),
            format!("{base}.svh"),
        );
        let (ti, ui, vi) = (self.info(&tn), self.info(&un), self.info(&vn));
        let check_bounds = |name: &str, info: &crate::st::TInfo| -> u64 {
            let flen = self.st.maps[info.file].len();
            assert!(
                info.end >= info.start && info.end <= flen,
                "{name}: byte range [{}..{}] exceeds file length {flen}",
                info.start,
                info.end
            );
            (info.end - info.start) as u64
        };
        let (tb, ub, vb) = (
            check_bounds(&tn, ti),
            check_bounds(&un, ui),
            check_bounds(&vn, vi),
        );
        let (_, _, k, n, rate_n) = crate::stq::validate_dense_stq_tensor(
            base,
            &ti.dtype,
            &ti.shape,
            tb,
            &ui.dtype,
            &ui.shape,
            ub,
            &vi.dtype,
            &vi.shape,
            vb,
            Some(expected_kn),
            true,
        )
        .unwrap_or_else(|e| panic!("stq_mat invalid checkpoint bounds: {e}"));
        let (trellis, td) = a.alloc(tb as usize);
        self.read_into(&tn, td);
        let (suh, ud) = a.alloc(ub as usize);
        self.read_into(&un, ud);
        let (svh, vd) = a.alloc(vb as usize);
        self.read_into(&vn, vd);
        StqM {
            trellis,
            suh,
            svh,
            k,
            n,
            rate_n,
        }
    }
    /// Load ragged STQ routed MoE experts directly via `F_NOCACHE` pread into contiguous gate/up and down pools + `em_g`/`em_d`.
    pub(crate) fn stq_moe(&self, a: &mut Arena, plan: &crate::stq::StqMoeLayerPlan) -> StqPe {
        // Keyed by normalized checkpoint-relative path, matching `StqMoeLayerPlan` sources.
        let fmap: HashMap<String, &std::fs::File> = (0..self.st.files.len())
            .map(|fi| self.st.shard_name(fi))
            .zip(&self.files)
            .collect();
        let pread = |fname: &str, off: u64, dst: &mut [u8]| {
            let f = fmap
                .get(fname)
                .unwrap_or_else(|| panic!("stq_moe: shard {fname} not in store"));
            f.read_exact_at(dst, off)
                .unwrap_or_else(|e| panic!("stq_moe pread {fname}@{off}: {e}"));
        };
        let (tr_gu, tr_gu_b) = a.alloc(plan.trellis_gu_bytes as usize);
        let tr_gu_ptr = tr_gu_b.as_mut_ptr();
        let (su_gu, su_gu_b) = a.alloc(plan.suh_gu_bytes as usize);
        let su_gu_ptr = su_gu_b.as_mut_ptr();
        let (sv_gu, sv_gu_b) = a.alloc(plan.svh_gu_bytes as usize);
        let sv_gu_ptr = sv_gu_b.as_mut_ptr();
        // k_stq_egu_rag reads suh / svh as half4 (8 B) from suh_gu + suh_off (+ D for up) and svh_gu + svh_off
        // (+ 128-col block, + I for up): the pool's 256 B-aligned arena base plus offsets % 4 == 0 keep loads aligned.
        for (e, em) in plan.em_g.iter().enumerate() {
            assert!(
                em.suh_off % 4 == 0 && em.svh_off % 4 == 0,
                "k_stq_egu_rag half4 suh/svh loads need offsets % 4 == 0 (expert {e}: suh {} svh {})",
                em.suh_off,
                em.svh_off
            );
        }
        let (em_g, em_g_b) = a.alloc(std::mem::size_of_val(plan.em_g.as_slice()));
        unsafe {
            std::ptr::copy_nonoverlapping(
                plan.em_g.as_ptr() as *const u8,
                em_g_b.as_mut_ptr(),
                em_g_b.len(),
            );
        }
        let (tr_dn, tr_dn_b) = a.alloc(plan.trellis_dn_bytes as usize);
        let tr_dn_ptr = tr_dn_b.as_mut_ptr();
        let (su_dn, su_dn_b) = a.alloc(plan.suh_dn_bytes as usize);
        let su_dn_ptr = su_dn_b.as_mut_ptr();
        let (sv_dn, sv_dn_b) = a.alloc(plan.svh_dn_bytes as usize);
        let sv_dn_ptr = sv_dn_b.as_mut_ptr();
        let (em_d, em_d_b) = a.alloc(std::mem::size_of_val(plan.em_d.as_slice()));
        unsafe {
            std::ptr::copy_nonoverlapping(
                plan.em_d.as_ptr() as *const u8,
                em_d_b.as_mut_ptr(),
                em_d_b.len(),
            );
        }
        for e in 0..plan.num_experts {
            let em = plan.em_g[e];
            let gg = &plan.groups_g[em.group_idx as usize];
            let gu = &plan.groups_u[em.group_idx as usize];
            let le = em.local_e as usize;
            let tr_b = gg.in_tiles * gg.out_tiles * gg.rate_n * 2;
            let su_b = gg.in_tiles * 16 * 2;
            let sv_b = gg.out_tiles * 16 * 2;
            let (td0, ud0, vd0) = (
                (em.trellis_u16_off as usize) * 2,
                (em.suh_off as usize) * 2,
                (em.svh_off as usize) * 2,
            );
            unsafe {
                pread(
                    &gg.trellis_file,
                    gg.trellis_off + (le * tr_b) as u64,
                    std::slice::from_raw_parts_mut(tr_gu_ptr.add(td0), tr_b),
                );
                pread(
                    &gu.trellis_file,
                    gu.trellis_off + (le * tr_b) as u64,
                    std::slice::from_raw_parts_mut(tr_gu_ptr.add(td0 + tr_b), tr_b),
                );
                pread(
                    &gg.suh_file,
                    gg.suh_off + (le * su_b) as u64,
                    std::slice::from_raw_parts_mut(su_gu_ptr.add(ud0), su_b),
                );
                pread(
                    &gu.suh_file,
                    gu.suh_off + (le * su_b) as u64,
                    std::slice::from_raw_parts_mut(su_gu_ptr.add(ud0 + su_b), su_b),
                );
                pread(
                    &gg.svh_file,
                    gg.svh_off + (le * sv_b) as u64,
                    std::slice::from_raw_parts_mut(sv_gu_ptr.add(vd0), sv_b),
                );
                pread(
                    &gu.svh_file,
                    gu.svh_off + (le * sv_b) as u64,
                    std::slice::from_raw_parts_mut(sv_gu_ptr.add(vd0 + sv_b), sv_b),
                );
            }
            let ed = plan.em_d[e];
            let gd = &plan.groups_d[ed.group_idx as usize];
            let led = ed.local_e as usize;
            let tr_db = gd.in_tiles * gd.out_tiles * gd.rate_n * 2;
            let su_db = gd.in_tiles * 16 * 2;
            let sv_db = gd.out_tiles * 16 * 2;
            let (tdd, udd, vdd) = (
                (ed.trellis_u16_off as usize) * 2,
                (ed.suh_off as usize) * 2,
                (ed.svh_off as usize) * 2,
            );
            unsafe {
                pread(
                    &gd.trellis_file,
                    gd.trellis_off + (led * tr_db) as u64,
                    std::slice::from_raw_parts_mut(tr_dn_ptr.add(tdd), tr_db),
                );
                pread(
                    &gd.suh_file,
                    gd.suh_off + (led * su_db) as u64,
                    std::slice::from_raw_parts_mut(su_dn_ptr.add(udd), su_db),
                );
                pread(
                    &gd.svh_file,
                    gd.svh_off + (led * sv_db) as u64,
                    std::slice::from_raw_parts_mut(sv_dn_ptr.add(vdd), sv_db),
                );
            }
        }
        StqPe {
            tr_gu,
            su_gu,
            sv_gu,
            em_g,
            tr_dn,
            su_dn,
            sv_dn,
            em_d,
        }
    }
    /// (rows, K, bits, gs) of an MLX affine matrix; `all`: stacked experts as one matrix.
    /// Derives `gs in {64, 128}` from manifest affine `group_size` overrides and `weight`/`scales` shapes.
    pub(super) fn meta(&self, base: &str, all: bool) -> (usize, usize, usize, usize) {
        let wname = format!("{base}.weight");
        let (st, _) = self.src(&wname);
        let w = st.info(&wname);
        let s = self.info(&format!("{base}.scales"));
        let wc = w.shape[w.shape.len() - 1];
        let ng = s.shape[s.shape.len() - 1];
        let hint = st.affine_gs_hint(base);
        let (gs, bits) = crate::st::infer_affine_gs_bits(wc, ng, hint).unwrap_or_else(|| {
            panic!("{base}: cannot infer affine (gs, bits) from wc={wc}, ng={ng}, hint={hint:?}")
        });
        let k = ng * gs;
        let n = if all {
            w.shape[..w.shape.len() - 1].iter().product()
        } else {
            w.shape[w.shape.len() - 2]
        };
        (n, k, bits, gs)
    }
    pub(crate) fn raw(&self, a: &mut Arena, name: &str) -> u64 {
        let (o, d) = a.alloc(self.bytes_of(name));
        self.read_into(name, d);
        o
    }
    /// layout passes into the arena: concat_rows(parts) [+ kslices(w)], 4-bit nibble order, s|b packed
    /// (q, scales, biases) bytes of an 8/4-bit MLX matrix; with Q38_DENSE4 (dense4()) 8-bit dense matrices are
    /// re-quantized to MLX affine 4-bit g64 (RTN; the speed probe of the dense 4-bit recompression)
    pub(super) fn qsb(
        &self,
        p: &str,
        bits: usize,
        gs: usize,
        n: usize,
        k: usize,
    ) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let (q, s, b) = (
            self.read(&format!("{p}.weight")),
            self.read(&format!("{p}.scales")),
            self.read(&format!("{p}.biases")),
        );
        if bits != 8 || !rtn4(p) {
            return (q, s, b);
        }
        assert_eq!(gs, 64, "{p}: Q38_DENSE4 RTN4 expects gs=64, got {gs}");
        let bf = |u: &[u8], i: usize| {
            f32::from_bits((u16::from_le_bytes([u[2 * i], u[2 * i + 1]]) as u32) << 16)
        };
        let tobf = |f: f32| {
            let u = f.to_bits();
            ((u + 0x7fff + ((u >> 16) & 1)) >> 16) as u16
        };
        let ng = k / gs;
        let (mut q4, mut s4, mut b4) = (
            vec![0u8; n * k / 2],
            vec![0u8; n * ng * 2],
            vec![0u8; n * ng * 2],
        );
        for r in 0..n {
            for g in 0..ng {
                let gi = r * ng + g;
                let (sc, bi) = (bf(&s, gi), bf(&b, gi));
                let w: Vec<f32> = (0..gs)
                    .map(|j| sc * q[r * k + g * gs + j] as f32 + bi)
                    .collect();
                let (lo, hi) = w
                    .iter()
                    .fold((f32::MAX, f32::MIN), |m, &x| (m.0.min(x), m.1.max(x)));
                let sc4 = f32::from_bits((tobf(((hi - lo) / 15.0).max(1e-8)) as u32) << 16);
                let bi4 = f32::from_bits((tobf(lo) as u32) << 16);
                s4[2 * gi..2 * gi + 2].copy_from_slice(&tobf(sc4).to_le_bytes());
                b4[2 * gi..2 * gi + 2].copy_from_slice(&tobf(bi4).to_le_bytes());
                for j in 0..gs {
                    let v = ((w[j] - bi4) / sc4).round().clamp(0.0, 15.0) as u8;
                    let e = r * k + g * gs + j; // MLX 4-bit: element e in nibble e % 8 of u32 e / 8 (little-endian)
                    q4[e / 2] |= v << (4 * (e % 2));
                }
            }
        }
        (q4, s4, b4)
    }
    pub(crate) fn mat(
        &self,
        a: &mut Arena,
        parts: &[String],
        all: bool,
        kslice: Option<usize>,
    ) -> M {
        let metas: Vec<_> = parts.iter().map(|p| self.meta(p, all)).collect();
        let (k, bits0, gs) = (metas[0].1, metas[0].2, metas[0].3);
        assert!(metas.iter().all(|m| m.1 == k && m.2 == bits0 && m.3 == gs));
        let bits = if bits0 == 8 && parts.iter().any(|p| rtn4(p)) {
            assert!(parts.iter().all(|p| rtn4(p)));
            4
        } else {
            bits0
        };
        let n: usize = metas.iter().map(|m| m.0).sum();
        let (rb, ng) = (k * bits / 8, k / gs);
        let (qo, qd) = a.alloc(n * rb);
        let qd = unsafe { std::slice::from_raw_parts_mut(qd.as_mut_ptr(), qd.len()) };
        let (so, sd) = a.alloc(n * ng * 4);
        let sd = unsafe { std::slice::from_raw_parts_mut(sd.as_mut_ptr() as *mut u32, n * ng) };
        let mut r0 = 0;
        for (p, m) in parts.iter().zip(&metas) {
            let (q, s, b) = self.qsb(p, bits0, gs, m.0, k);
            if let Some(w) = kslice {
                assert!(parts.len() == 1 && k % w == 0 && w % gs == 0);
                let (sw, gw) = (w * bits / 8, w / gs);
                for sl in 0..k / w {
                    for r in 0..n {
                        qd[(sl * n + r) * sw..(sl * n + r + 1) * sw]
                            .copy_from_slice(&q[r * rb + sl * sw..r * rb + (sl + 1) * sw]);
                        for g in 0..gw {
                            let gi = r * ng + sl * gw + g;
                            sd[(sl * n + r) * gw + g] =
                                u16::from_le_bytes([s[2 * gi], s[2 * gi + 1]]) as u32
                                    | (u16::from_le_bytes([b[2 * gi], b[2 * gi + 1]]) as u32) << 16;
                        }
                    }
                }
            } else {
                qd[r0 * rb..(r0 + m.0) * rb].copy_from_slice(&q);
                for g in 0..m.0 * ng {
                    sd[r0 * ng + g] = u16::from_le_bytes([s[2 * g], s[2 * g + 1]]) as u32
                        | (u16::from_le_bytes([b[2 * g], b[2 * g + 1]]) as u32) << 16;
                }
            }
            r0 += m.0;
        }
        if bits == 4 && !(all && moe_sep(&parts[0])) {
            nibble_perm(qd)
        } else if bits != 4 {
            assert_eq!(bits, 8)
        }
        M {
            q: qo,
            sb: so,
            n,
            k: kslice.unwrap_or(k),
            bits,
            gs,
            sg: 0,
            fr: false,
        }
    }
}

impl<'a> Loader<'a> {
    /// layout pass for the expert gate/up pair: [E][rpe] gate rows and [E][rpe] up rows -> [E][gate rpe | up rpe]
    /// (one gathered GEMV over 10 x 2*rpe rows instead of 20 per-expert slices)
    pub(super) fn mat_gu(&self, a: &mut Arena, g: &str, u: &str, ne: usize, rpe: usize) -> M {
        let (n1, k, bits, gs) = self.meta(g, true);
        assert_eq!(
            (n1, self.meta(u, true)),
            (ne * rpe, (ne * rpe, k, bits, gs))
        );
        let (rb, ng, n) = (k * bits / 8, k / gs, 2 * n1);
        let (qo, qd) = a.alloc(n * rb);
        let qd = unsafe { std::slice::from_raw_parts_mut(qd.as_mut_ptr(), qd.len()) };
        let (so, sd) = a.alloc(n * ng * 4);
        let sd = unsafe { std::slice::from_raw_parts_mut(sd.as_mut_ptr() as *mut u32, n * ng) };
        for (pi, p) in [g, u].iter().enumerate() {
            let (q, sc, bi) = (
                self.read(&format!("{p}.weight")),
                self.read(&format!("{p}.scales")),
                self.read(&format!("{p}.biases")),
            );
            for e in 0..ne {
                for r in 0..rpe {
                    let (src, dst) = (e * rpe + r, e * 2 * rpe + pi * rpe + r);
                    qd[dst * rb..(dst + 1) * rb].copy_from_slice(&q[src * rb..(src + 1) * rb]);
                    for gi in 0..ng {
                        let si = src * ng + gi;
                        sd[dst * ng + gi] = u16::from_le_bytes([sc[2 * si], sc[2 * si + 1]]) as u32
                            | (u16::from_le_bytes([bi[2 * si], bi[2 * si + 1]]) as u32) << 16;
                    }
                }
            }
        }
        if bits == 4 && !moe_sep(g) {
            nibble_perm(qd)
        } else if bits != 4 {
            assert_eq!(bits, 8)
        }
        M {
            q: qo,
            sb: so,
            n,
            k,
            bits,
            gs,
            sg: 0,
            fr: false,
        }
    }
}
