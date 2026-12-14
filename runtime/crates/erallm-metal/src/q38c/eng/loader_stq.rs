use super::*;

impl<'a> Loader<'a> {
    /// route A when every part has a 3-bit export, else the 8/4-bit matrix
    pub(crate) fn mat_any(&self, a: &mut Arena, parts: &[String], kslice: Option<usize>) -> M {
        for p in parts {
            self.assert_single_tensor_family(p);
        }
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
        self.assert_single_tensor_family(base);
        if !self.has_stq(base) && self.is_raw_dense(base) {
            let (k, n) = expected_kn;
            let m = self.raw_bf16_mat(a, &[base.to_string()], &[(n, k)]);
            return StqM::raw_bf16(m.q, m.k, m.n);
        }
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
        let (tr_gu_ptr, tr_gu_len) = (tr_gu_b.as_mut_ptr(), tr_gu_b.len());
        let (su_gu, su_gu_b) = a.alloc(plan.suh_gu_bytes as usize);
        let (su_gu_ptr, su_gu_len) = (su_gu_b.as_mut_ptr(), su_gu_b.len());
        let (sv_gu, sv_gu_b) = a.alloc(plan.svh_gu_bytes as usize);
        let (sv_gu_ptr, sv_gu_len) = (sv_gu_b.as_mut_ptr(), sv_gu_b.len());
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
        let (tr_dn_ptr, tr_dn_len) = (tr_dn_b.as_mut_ptr(), tr_dn_b.len());
        let (su_dn, su_dn_b) = a.alloc(plan.suh_dn_bytes as usize);
        let (su_dn_ptr, su_dn_len) = (su_dn_b.as_mut_ptr(), su_dn_b.len());
        let (sv_dn, sv_dn_b) = a.alloc(plan.svh_dn_bytes as usize);
        let (sv_dn_ptr, sv_dn_len) = (sv_dn_b.as_mut_ptr(), sv_dn_b.len());
        let (em_d, em_d_b) = a.alloc(std::mem::size_of_val(plan.em_d.as_slice()));
        unsafe {
            std::ptr::copy_nonoverlapping(
                plan.em_d.as_ptr() as *const u8,
                em_d_b.as_mut_ptr(),
                em_d_b.len(),
            );
        }
        // SAFETY: the six `Arena::alloc` calls above returned disjoint regions inside the same
        // Metal buffer and no further `Arena::alloc` runs while these slices are live.
        let (tr_gu_s, su_gu_s, sv_gu_s, tr_dn_s, su_dn_s, sv_dn_s) = unsafe {
            (
                std::slice::from_raw_parts_mut(tr_gu_ptr, tr_gu_len),
                std::slice::from_raw_parts_mut(su_gu_ptr, su_gu_len),
                std::slice::from_raw_parts_mut(sv_gu_ptr, sv_gu_len),
                std::slice::from_raw_parts_mut(tr_dn_ptr, tr_dn_len),
                std::slice::from_raw_parts_mut(su_dn_ptr, su_dn_len),
                std::slice::from_raw_parts_mut(sv_dn_ptr, sv_dn_len),
            )
        };
        coalesced_load_moe_pools(
            plan, tr_gu_s, su_gu_s, sv_gu_s, tr_dn_s, su_dn_s, sv_dn_s, pread,
        );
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
        for p in parts {
            self.assert_single_tensor_family(p);
        }
        // Raw dense parts carry no scales to cross-check, so they load only through the shape-checked `mat_shaped`.
        assert!(
            !parts.iter().any(|p| self.is_raw_dense(p)),
            "{parts:?}: raw dense (CODEC_RAW) parts need exact per-part [N, K] (Loader::mat_shaped)"
        );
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

/// Coalesced `F_NOCACHE` pread loader for ragged STQ MoE pools:
/// - `down_proj` (`groups_d`) is contiguous on disk AND in the arena -> 3 direct `pread`s per group.
/// - `gate_proj`/`up_proj` (`groups_g`/`groups_u`) are interleaved `[gate | up]` per expert in the arena ->
///   read contiguous per-group chunks (<= 4 MiB reusable scratch; 1 `pread`/group for `suh`/`svh`) and scatter.
#[allow(clippy::too_many_arguments)]
fn coalesced_load_moe_pools<F>(
    plan: &crate::stq::StqMoeLayerPlan,
    tr_gu: &mut [u8],
    su_gu: &mut [u8],
    sv_gu: &mut [u8],
    tr_dn: &mut [u8],
    su_dn: &mut [u8],
    sv_dn: &mut [u8],
    mut pread: F,
) where
    F: FnMut(&str, u64, &mut [u8]),
{
    const MAX_SCRATCH_BYTES: usize = 4 * 1024 * 1024;
    let mut scratch = Vec::<u8>::new();

    let mut scatter_group = |fname: &str,
                             file_off: u64,
                             count: usize,
                             elem_b: usize,
                             dst: &mut [u8],
                             dst_base: usize,
                             slot: usize| {
        if count == 0 || elem_b == 0 {
            return;
        }
        let chunk_e = (MAX_SCRATCH_BYTES / elem_b).clamp(1, count);
        let mut done = 0usize;
        while done < count {
            let n = (count - done).min(chunk_e);
            let bytes = n * elem_b;
            scratch.resize(bytes, 0);
            pread(
                fname,
                file_off + (done * elem_b) as u64,
                &mut scratch[..bytes],
            );
            for i in 0..n {
                let le = done + i;
                let dst_off = dst_base + (le * 2 + slot) * elem_b;
                dst[dst_off..dst_off + elem_b]
                    .copy_from_slice(&scratch[i * elem_b..(i + 1) * elem_b]);
            }
            done += n;
        }
    };

    // Gate/Up groups: verify exact contiguous interleaved layout against `plan.em_g`.
    let mut e_base = 0usize;
    for (gg, gu) in plan.groups_g.iter().zip(&plan.groups_u) {
        assert_eq!(gg.count, gu.count, "stq_moe: gate/up group count mismatch");
        let count = gg.count;
        if count == 0 {
            continue;
        }
        let tr_b = gg.in_tiles * gg.out_tiles * gg.rate_n * 2;
        let su_b = gg.in_tiles * 16 * 2;
        let sv_b = gg.out_tiles * 16 * 2;
        let em0 = plan.em_g[e_base];
        let (tr_base, su_base, sv_base) = (
            (em0.trellis_u16_off as usize) * 2,
            (em0.suh_off as usize) * 2,
            (em0.svh_off as usize) * 2,
        );
        for le in 0..count {
            let em = plan.em_g[e_base + le];
            assert_eq!(em.group_idx, gg.group_idx);
            assert_eq!(em.local_e as usize, le);
            assert_eq!((em.trellis_u16_off as usize) * 2, tr_base + le * 2 * tr_b);
            assert_eq!((em.suh_off as usize) * 2, su_base + le * 2 * su_b);
            assert_eq!((em.svh_off as usize) * 2, sv_base + le * 2 * sv_b);
        }
        scatter_group(
            &gg.trellis_file,
            gg.trellis_off,
            count,
            tr_b,
            tr_gu,
            tr_base,
            0,
        );
        scatter_group(
            &gu.trellis_file,
            gu.trellis_off,
            count,
            tr_b,
            tr_gu,
            tr_base,
            1,
        );
        scatter_group(&gg.suh_file, gg.suh_off, count, su_b, su_gu, su_base, 0);
        scatter_group(&gu.suh_file, gu.suh_off, count, su_b, su_gu, su_base, 1);
        scatter_group(&gg.svh_file, gg.svh_off, count, sv_b, sv_gu, sv_base, 0);
        scatter_group(&gu.svh_file, gu.svh_off, count, sv_b, sv_gu, sv_base, 1);
        e_base += count;
    }
    assert_eq!(
        e_base, plan.num_experts,
        "stq_moe: gate/up expert count mismatch"
    );

    // Down groups: strictly contiguous on disk and in the arena -> 3 direct `pread`s per group.
    let mut ed_base = 0usize;
    for gd in &plan.groups_d {
        let count = gd.count;
        if count == 0 {
            continue;
        }
        let tr_b = gd.in_tiles * gd.out_tiles * gd.rate_n * 2;
        let su_b = gd.in_tiles * 16 * 2;
        let sv_b = gd.out_tiles * 16 * 2;
        let ed0 = plan.em_d[ed_base];
        let (tr_base, su_base, sv_base) = (
            (ed0.trellis_u16_off as usize) * 2,
            (ed0.suh_off as usize) * 2,
            (ed0.svh_off as usize) * 2,
        );
        for le in 0..count {
            let ed = plan.em_d[ed_base + le];
            assert_eq!(ed.group_idx, gd.group_idx);
            assert_eq!(ed.local_e as usize, le);
            assert_eq!((ed.trellis_u16_off as usize) * 2, tr_base + le * tr_b);
            assert_eq!((ed.suh_off as usize) * 2, su_base + le * su_b);
            assert_eq!((ed.svh_off as usize) * 2, sv_base + le * sv_b);
        }
        pread(
            &gd.trellis_file,
            gd.trellis_off,
            &mut tr_dn[tr_base..tr_base + count * tr_b],
        );
        pread(
            &gd.suh_file,
            gd.suh_off,
            &mut su_dn[su_base..su_base + count * su_b],
        );
        pread(
            &gd.svh_file,
            gd.svh_off,
            &mut sv_dn[sv_base..sv_base + count * sv_b],
        );
        ed_base += count;
    }
    assert_eq!(
        ed_base, plan.num_experts,
        "stq_moe: down expert count mismatch"
    );
}

#[cfg(test)]
mod stq_moe_coalesce_tests {
    use super::*;
    use crate::stq::{StqExpertGroupSrc, StqExpertMeta, StqMoeLayerPlan};

    #[test]
    fn coalesced_stq_moe_loader_matches_per_expert_layout_bit_exact() {
        // Two heterogeneous gate/up groups (3 + 5 experts, rates 3 and 4) and
        // three heterogeneous down groups (2 + 3 + 3 experts, rates 2, 3, 4).
        let mk_group = |gi: u16,
                        count: usize,
                        it: usize,
                        ot: usize,
                        rate_n: usize,
                        tag: &str,
                        base_off: u64| {
            let tr_bytes = (count * it * ot * rate_n * 2) as u64;
            let su_bytes = (count * it * 16 * 2) as u64;
            StqExpertGroupSrc {
                group_idx: gi,
                count,
                in_tiles: it,
                out_tiles: ot,
                rate_n,
                trellis_file: format!("{tag}_g{gi}.safetensors"),
                trellis_off: base_off,
                suh_file: format!("{tag}_g{gi}.safetensors"),
                suh_off: base_off + tr_bytes,
                svh_file: format!("{tag}_g{gi}.safetensors"),
                svh_off: base_off + tr_bytes + su_bytes,
            }
        };
        let groups_g = vec![
            mk_group(0, 3, 2, 1, 3, "gate", 64),
            mk_group(1, 5, 2, 1, 4, "gate", 128),
        ];
        let groups_u = vec![
            mk_group(0, 3, 2, 1, 3, "up", 32),
            mk_group(1, 5, 2, 1, 4, "up", 96),
        ];
        let groups_d = vec![
            mk_group(0, 2, 1, 2, 2, "down", 16),
            mk_group(1, 3, 1, 2, 3, "down", 48),
            mk_group(2, 3, 1, 2, 4, "down", 80),
        ];

        let mut em_g = Vec::new();
        let (mut tr_gu_u16, mut su_gu_u16, mut sv_gu_u16) = (0u64, 0u64, 0u64);
        for gg in &groups_g {
            let (pt, pu, pv) = (
                (gg.in_tiles * gg.out_tiles * gg.rate_n) as u64,
                (gg.in_tiles * 16) as u64,
                (gg.out_tiles * 16) as u64,
            );
            for le in 0..gg.count {
                em_g.push(StqExpertMeta {
                    rate_n: gg.rate_n as u16,
                    group_idx: gg.group_idx,
                    local_e: le as u16,
                    _pad: 0,
                    trellis_u16_off: tr_gu_u16,
                    suh_off: su_gu_u16,
                    svh_off: sv_gu_u16,
                });
                tr_gu_u16 += 2 * pt;
                su_gu_u16 += 2 * pu;
                sv_gu_u16 += 2 * pv;
            }
        }
        let mut em_d = Vec::new();
        let (mut tr_dn_u16, mut su_dn_u16, mut sv_dn_u16) = (0u64, 0u64, 0u64);
        for gd in &groups_d {
            let (pt, pu, pv) = (
                (gd.in_tiles * gd.out_tiles * gd.rate_n) as u64,
                (gd.in_tiles * 16) as u64,
                (gd.out_tiles * 16) as u64,
            );
            for le in 0..gd.count {
                em_d.push(StqExpertMeta {
                    rate_n: gd.rate_n as u16,
                    group_idx: gd.group_idx,
                    local_e: le as u16,
                    _pad: 0,
                    trellis_u16_off: tr_dn_u16,
                    suh_off: su_dn_u16,
                    svh_off: sv_dn_u16,
                });
                tr_dn_u16 += pt;
                su_dn_u16 += pu;
                sv_dn_u16 += pv;
            }
        }
        let plan = StqMoeLayerPlan {
            layer_idx: 0,
            is_mtp: false,
            num_experts: 8,
            num_groups_g: groups_g.len(),
            num_groups_d: groups_d.len(),
            em_g,
            em_d,
            trellis_gu_bytes: tr_gu_u16 * 2,
            suh_gu_bytes: su_gu_u16 * 2,
            svh_gu_bytes: sv_gu_u16 * 2,
            pool_bytes_gu: 0,
            trellis_dn_bytes: tr_dn_u16 * 2,
            suh_dn_bytes: su_dn_u16 * 2,
            svh_dn_bytes: sv_dn_u16 * 2,
            pool_bytes_dn: 0,
            groups_g,
            groups_u,
            groups_d,
        };

        let synth_byte = |fname: &str, off: u64| -> u8 {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for b in fname.as_bytes() {
                h ^= u64::from(*b);
                h = h.wrapping_mul(0x100_0000_01b3);
            }
            h ^= off.wrapping_mul(0x9e37_79b9_7f4a_7c15);
            (h ^ (h >> 32)) as u8
        };
        let fill = |fname: &str, off: u64, dst: &mut [u8]| {
            for (i, b) in dst.iter_mut().enumerate() {
                *b = synth_byte(fname, off + i as u64);
            }
        };

        let mut coal_calls = 0usize;
        let mut c_tr_gu = vec![0u8; plan.trellis_gu_bytes as usize];
        let mut c_su_gu = vec![0u8; plan.suh_gu_bytes as usize];
        let mut c_sv_gu = vec![0u8; plan.svh_gu_bytes as usize];
        let mut c_tr_dn = vec![0u8; plan.trellis_dn_bytes as usize];
        let mut c_su_dn = vec![0u8; plan.suh_dn_bytes as usize];
        let mut c_sv_dn = vec![0u8; plan.svh_dn_bytes as usize];
        coalesced_load_moe_pools(
            &plan,
            &mut c_tr_gu,
            &mut c_su_gu,
            &mut c_sv_gu,
            &mut c_tr_dn,
            &mut c_su_dn,
            &mut c_sv_dn,
            |fname, off, dst| {
                coal_calls += 1;
                fill(fname, off, dst);
            },
        );

        let mut r_tr_gu = vec![0u8; plan.trellis_gu_bytes as usize];
        let mut r_su_gu = vec![0u8; plan.suh_gu_bytes as usize];
        let mut r_sv_gu = vec![0u8; plan.svh_gu_bytes as usize];
        let mut r_tr_dn = vec![0u8; plan.trellis_dn_bytes as usize];
        let mut r_su_dn = vec![0u8; plan.suh_dn_bytes as usize];
        let mut r_sv_dn = vec![0u8; plan.svh_dn_bytes as usize];
        for e in 0..plan.num_experts {
            let em = plan.em_g[e];
            let gg = &plan.groups_g[em.group_idx as usize];
            let gu = &plan.groups_u[em.group_idx as usize];
            let le = em.local_e as usize;
            let (tr_b, su_b, sv_b) = (
                gg.in_tiles * gg.out_tiles * gg.rate_n * 2,
                gg.in_tiles * 16 * 2,
                gg.out_tiles * 16 * 2,
            );
            let (td0, ud0, vd0) = (
                (em.trellis_u16_off as usize) * 2,
                (em.suh_off as usize) * 2,
                (em.svh_off as usize) * 2,
            );
            fill(
                &gg.trellis_file,
                gg.trellis_off + (le * tr_b) as u64,
                &mut r_tr_gu[td0..td0 + tr_b],
            );
            fill(
                &gu.trellis_file,
                gu.trellis_off + (le * tr_b) as u64,
                &mut r_tr_gu[td0 + tr_b..td0 + 2 * tr_b],
            );
            fill(
                &gg.suh_file,
                gg.suh_off + (le * su_b) as u64,
                &mut r_su_gu[ud0..ud0 + su_b],
            );
            fill(
                &gu.suh_file,
                gu.suh_off + (le * su_b) as u64,
                &mut r_su_gu[ud0 + su_b..ud0 + 2 * su_b],
            );
            fill(
                &gg.svh_file,
                gg.svh_off + (le * sv_b) as u64,
                &mut r_sv_gu[vd0..vd0 + sv_b],
            );
            fill(
                &gu.svh_file,
                gu.svh_off + (le * sv_b) as u64,
                &mut r_sv_gu[vd0 + sv_b..vd0 + 2 * sv_b],
            );

            let ed = plan.em_d[e];
            let gd = &plan.groups_d[ed.group_idx as usize];
            let led = ed.local_e as usize;
            let (tr_db, su_db, sv_db) = (
                gd.in_tiles * gd.out_tiles * gd.rate_n * 2,
                gd.in_tiles * 16 * 2,
                gd.out_tiles * 16 * 2,
            );
            let (tdd, udd, vdd) = (
                (ed.trellis_u16_off as usize) * 2,
                (ed.suh_off as usize) * 2,
                (ed.svh_off as usize) * 2,
            );
            fill(
                &gd.trellis_file,
                gd.trellis_off + (led * tr_db) as u64,
                &mut r_tr_dn[tdd..tdd + tr_db],
            );
            fill(
                &gd.suh_file,
                gd.suh_off + (led * su_db) as u64,
                &mut r_su_dn[udd..udd + su_db],
            );
            fill(
                &gd.svh_file,
                gd.svh_off + (led * sv_db) as u64,
                &mut r_sv_dn[vdd..vdd + sv_db],
            );
        }

        assert_eq!(c_tr_gu, r_tr_gu);
        assert_eq!(c_su_gu, r_su_gu);
        assert_eq!(c_sv_gu, r_sv_gu);
        assert_eq!(c_tr_dn, r_tr_dn);
        assert_eq!(c_su_dn, r_su_dn);
        assert_eq!(c_sv_dn, r_sv_dn);
        // 2 gate/up groups * 6 + 3 down groups * 3 = 21 preads vs 8 * 9 = 72 per-expert preads.
        assert_eq!(coal_calls, 21);
    }
}
