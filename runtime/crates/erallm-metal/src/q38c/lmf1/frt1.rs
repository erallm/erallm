use super::*;

// ---------------------------------------------------------------------------------------------------------------------
// q38c integration (Q38_LMH=frt1): weights built from the q38c aff8 lm_head at load (cached in DATA/lmh_frt1.bin),
// greedy token = exact aff8 argmax over the FRT1 top-2048 (not certified like lmh38: 0/12288 misses on held-out states)
use metal::*;
use std::collections::HashMap;

pub(super) use erallm_assets::frt1::{chk_aff8_lm as chk, fwht128, sign128};

pub(super) fn validate_f1v2_header(
    b: &[u8],
    expected_v: usize,
    expected_h: u64,
    expected_d: usize,
    expected_len: usize,
) -> bool {
    b.len() == expected_len
        && b.len() >= 24
        && b[..4] == *b"F1v2"
        && u32::from_le_bytes(b[4..8].try_into().unwrap()) == expected_v as u32
        && u64::from_le_bytes(b[8..16].try_into().unwrap()) == expected_h
        && u64::from_le_bytes(b[16..24].try_into().unwrap()) == expected_d as u64
}

/// P4 [20][V] x 4 u32 (bit j of block g of row r = sign of (H_128 (sgn * (w_r - mean)))_j), S [20][V] f16 (mean |.|)
fn build(qs: &[u8], sb: &[u32]) -> (Vec<u32>, Vec<u16>, Vec<u32>) {
    let deq = |r: usize, j: usize| {
        let v = sb[r * NG64 + j / 64];
        f32::from_bits(v << 16) * qs[r * D + j] as f32 + f32::from_bits(v & 0xffff_0000)
    };
    let acc = std::sync::Mutex::new(vec![0f64; D]);
    lmh38::par_chunks(V, 4096, |r0, r1| {
        let mut s = vec![0f64; D];
        for r in r0..r1 {
            for j in 0..D {
                s[j] += deq(r, j) as f64;
            }
        }
        let mut a = acc.lock().unwrap();
        for j in 0..D {
            a[j] += s[j];
        }
    });
    let wm: Vec<f32> = acc
        .into_inner()
        .unwrap()
        .iter()
        .map(|&v| (v / V as f64) as f32)
        .collect();
    let sg = sign128();
    let mut p4 = vec![0u32; G128 * V * 4];
    let mut sc = vec![0u16; G128 * V];
    let mut er = vec![0f32; V];
    let (pp, sp, ep) = (
        p4.as_mut_ptr() as usize,
        sc.as_mut_ptr() as usize,
        er.as_mut_ptr() as usize,
    );
    lmh38::par_chunks(V, 2048, |r0, r1| {
        let mut b = [0f32; 128];
        for r in r0..r1 {
            let mut e2 = 0f64;
            for g in 0..G128 {
                for j in 0..128 {
                    b[j] = (deq(r, g * 128 + j) - wm[g * 128 + j]) * sg[j];
                }
                fwht128(&mut b);
                let (mut a, mut w) = (0f32, [0u32; 4]);
                for j in 0..128 {
                    a += b[j].abs();
                    if b[j] >= 0.0 {
                        w[j >> 5] |= 1 << (j & 31);
                    }
                }
                let h = crate::frt::f2h(a / 128.0);
                let sv = crate::frt::h2f(h);
                for j in 0..128 {
                    let d = (b[j] - if b[j] >= 0.0 { sv } else { -sv }) as f64;
                    e2 += d * d;
                }
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        w.as_ptr(),
                        (pp as *mut u32).add((g * V + r) * 4),
                        4,
                    );
                    *(sp as *mut u16).add(g * V + r) = h;
                }
            }
            unsafe { *(ep as *mut f32).add(r) = e2.sqrt() as f32 }
        }
    });
    // the NF rows with the largest FRT1 reconstruction error ||w_c - w^||: score error <= that * ||x||, always rescored
    let mut idx: Vec<u32> = (0..V as u32).collect();
    idx.sort_by(|&a, &b| er[b as usize].partial_cmp(&er[a as usize]).unwrap());
    eprintln!("lmh frt1: forced rows (largest error) {:?}... err {:.3}..{:.3}, median {:.3}; row 220 rank {}", &idx[..8], er[idx[0] as usize], er[idx[NF - 1] as usize],
        er[idx[V / 2] as usize], idx.iter().position(|&r| r == 220).unwrap());
    idx.truncate(NF);
    (p4, sc, idx)
}

/// rescore threadgroups (8 rows each): the TOPK candidates + the NF forced rows
const NRS: usize = (TOPK + NF) / 8;
/// per-token selection scratch (candidate list with the NF forced rows after TOPK)
struct Tk {
    meta: Buffer,
    hist: Buffer,
    cnt: Buffer,
    cut: Buffer,
    cand: Buffer,
    topl: Buffer,
    tgv: Buffer,
    tgr: Buffer,
    oval: Buffer,
}
/// xh [MMAX_LM][D], scores [MMAX_LM][V], mm [MMAX_LM][NTG_SCAN] float2
pub struct Frt1 {
    ps: HashMap<String, ComputePipelineState>,
    p4: Buffer,
    s: Buffer,
    sgn: Buffer,
    lm_q: Buffer,
    lm_sb: Buffer,
    xh: Buffer,
    scores: Buffer,
    mm: Buffer,
    tk: Vec<Tk>,
    pub(super) obc: bool,
}
impl Frt1 {
    /// Whether this affine FRT1 LM head supports the active model architecture (`D=2560, V=248320`).
    pub fn supports_cfg(cfg: &crate::model_cfg::ModelCfg) -> bool {
        cfg.d == D && cfg.vocab == V
    }
    pub fn new(dev: &Device, lm_q: &Buffer, lm_sb: &Buffer) -> Frt1 {
        let cfg = crate::model_cfg::global_cfg();
        assert!(
            Self::supports_cfg(cfg),
            "Frt1::new: affine FRT1 LM head requires d={D} vocab={V}, got d={} vocab={}",
            cfg.d,
            cfg.vocab
        );
        let need_q = (V * D) as u64;
        let need_sb = (V * NG64 * 4) as u64;
        assert!(
            lm_q.length() >= need_q && lm_sb.length() >= need_sb,
            "Frt1::new: lm buffer too small (lm_q {} < {need_q}, lm_sb {} < {need_sb})",
            lm_q.length(),
            lm_sb.length()
        );
        let t0 = std::time::Instant::now();
        let qs = unsafe { std::slice::from_raw_parts(lm_q.contents() as *const u8, V * D) };
        let sb = unsafe { std::slice::from_raw_parts(lm_sb.contents() as *const u32, V * NG64) };
        let (np, ns, nf) = (G128 * V * 16, G128 * V * 2, NF * 4);
        let h = chk(qs, sb);
        let path = format!("{}/lmh_frt1.bin", crate::run::data_dir());
        let path_ref = std::path::Path::new(&path);
        let opt = MTLResourceOptions::StorageModeShared;
        let expected_total = (24 + np + ns + nf) as u64;
        let loaded = (|| -> std::io::Result<(Buffer, Buffer, Vec<u32>)> {
            use std::io::Read;
            let mut hdr_buf = [0u8; 24];
            let mut f = super::open_cache_nofollow_header(path_ref, expected_total, &mut hdr_buf)?;
            if !validate_f1v2_header(&hdr_buf, V, h, D, 24) {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "FRT1 F1v2 cache header mismatch",
                ));
            }
            let (p4, s) = super::read_cache_p4_s(&mut f, dev, np, ns, opt)?;
            let mut fr_bytes = vec![0u8; nf];
            f.read_exact(&mut fr_bytes)?;
            super::ensure_cache_eof(&mut f)?;
            let fr = fr_bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            Ok((p4, s, fr))
        })();
        let (p4, s, fr, src) = match loaded {
            Ok((p4, s, fr)) => (p4, s, fr, "cache"),
            Err(_) => {
                let (p, sc, fr) = build(qs, sb);
                let (pb, sbb) = unsafe {
                    (
                        std::slice::from_raw_parts(p.as_ptr() as *const u8, np),
                        std::slice::from_raw_parts(sc.as_ptr() as *const u8, ns),
                    )
                };
                let mut hdr_bytes = [0u8; 24];
                hdr_bytes[0..4].copy_from_slice(b"F1v2");
                hdr_bytes[4..8].copy_from_slice(&(V as u32).to_le_bytes());
                hdr_bytes[8..16].copy_from_slice(&h.to_le_bytes());
                hdr_bytes[16..24].copy_from_slice(&(D as u64).to_le_bytes());
                let mut fr_bytes = Vec::with_capacity(nf);
                for r in &fr {
                    fr_bytes.extend_from_slice(&r.to_le_bytes());
                }
                if let Err(e) =
                    super::write_cache_atomic(path_ref, &[&hdr_bytes, pb, sbb, &fr_bytes])
                {
                    eprintln!("lmh frt1: cache not written ({e})");
                }
                (
                    dev.new_buffer_with_data(pb.as_ptr() as *const _, np as u64, opt),
                    dev.new_buffer_with_data(sbb.as_ptr() as *const _, ns as u64, opt),
                    fr,
                    "built",
                )
            }
        };
        let sg = sign128();
        let sgv: Vec<f32> = (0..D).map(|j| sg[j % 128]).collect();
        let sgn = dev.new_buffer_with_data(sgv.as_ptr() as *const _, (4 * D) as u64, opt);
        let opts = CompileOptions::new();
        opts.set_fast_math_enabled(false);
        let lib = dev
            .new_library_with_source(&lmh_frt1_msl(), &opts)
            .unwrap_or_else(|e| panic!("FRT1 MSL: {e}"));
        let ps = [
            "k_had128",
            "k_frt1_scan",
            "k_frt1_scan_obc",
            "k_stats",
            "k_hist",
            "k_cutoff",
            "k_compact",
            "k_aff8_rescore",
            "k_argmax_final",
            "k_phat",
            "k_phat_dd",
        ]
        .into_iter()
        .map(String::from)
        .chain((2..=MMAX_LM).map(|m| format!("k_frt1_scan_m{m}")))
        .map(|n| {
            let p = dev
                .new_compute_pipeline_state_with_function(&lib.get_function(&n, None).unwrap())
                .unwrap();
            (n, p)
        })
        .collect();
        let nb = |n: usize| dev.new_buffer((n.max(4) * 4) as u64, opt);
        eprintln!(
            "lmh frt1 (Had128 + FRT1-g128 -> top-{TOPK} -> exact aff8) {src} in {:.1}s",
            t0.elapsed().as_secs_f64()
        );
        let tk = (0..MMAX_LM)
            .map(|_| {
                let cand = nb(TOPK + NF);
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        fr.as_ptr(),
                        (cand.contents() as *mut u32).add(TOPK),
                        NF,
                    )
                };
                Tk {
                    meta: nb(4),
                    hist: nb(2048),
                    cnt: nb(4),
                    cut: nb(4),
                    cand,
                    topl: nb(TOPK + NF),
                    tgv: nb(NRS),
                    tgr: nb(NRS),
                    oval: nb(1),
                }
            })
            .collect();
        Frt1 {
            ps,
            p4,
            s,
            sgn,
            lm_q: lm_q.clone(),
            lm_sb: lm_sb.clone(),
            xh: nb(MMAX_LM * D),
            scores: nb(MMAX_LM * V),
            mm: nb(MMAX_LM * 2 * NTG_SCAN),
            tk,
            obc: std::env::var("Q38_FRT1_OBC")
                .map(|v| v != "0")
                .unwrap_or(false),
        }
    }
    fn go(
        &self,
        e: &ComputeCommandEncoderRef,
        k: &str,
        b: &[(&BufferRef, u64)],
        tgs: usize,
        th: usize,
    ) {
        self.go_g(e, k, b, tgs, th, None)
    }
    /// `ig`: indirect threadgroup counts at (buffer, offset) instead of `tgs` (R51 S2 masked tokens)
    fn go_g(
        &self,
        e: &ComputeCommandEncoderRef,
        k: &str,
        b: &[(&BufferRef, u64)],
        tgs: usize,
        th: usize,
        ig: Option<(&BufferRef, u64)>,
    ) {
        crate::eng::bar(e);
        e.set_compute_pipeline_state(&self.ps[k]);
        for (i, (x, o)) in b.iter().enumerate() {
            e.set_buffer(i as u64, Some(x), *o);
        }
        match ig {
            Some((ib, o)) => {
                e.dispatch_thread_groups_indirect(ib, o, MTLSize::new(th as u64, 1, 1))
            }
            None => e.dispatch_thread_groups(
                MTLSize::new(tgs as u64, 1, 1),
                MTLSize::new(th as u64, 1, 1),
            ),
        }
    }
    /// Q38_MTP_DYN: the max-softmax of the last encode (token 0 scratch) -> f32 at out + off
    pub fn encode_phat(&self, e: &ComputeCommandEncoderRef, out: &BufferRef, off: u64) {
        let k = &self.tk[0];
        if crate::eng::phat_dedup() {
            self.go(
                e,
                "k_phat_dd",
                &[(&k.topl, 0), (&k.oval, 0), (out, off), (&k.cand, 0)],
                1,
                256,
            );
        } else {
            self.go(
                e,
                "k_phat",
                &[(&k.topl, 0), (&k.oval, 0), (out, off)],
                1,
                256,
            );
        }
    }
    /// greedy token of x (D floats at x_off) -> u32 at out + out_off
    pub fn encode(
        &self,
        e: &ComputeCommandEncoderRef,
        x: &BufferRef,
        x_off: u64,
        out: &BufferRef,
        out_off: u64,
    ) {
        self.encode_m(e, x, &[x_off], out, &[out_off])
    }
    /// greedy tokens of M hidden states (x + xo[t]) -> out + oo[t]: one FRT1 scan pass for all M (M = MMAX_LM), then the
    /// per-token selection / exact rescore (each token bit-identical to the M = 1 call)
    pub fn encode_m(
        &self,
        e: &ComputeCommandEncoderRef,
        x: &BufferRef,
        xo: &[u64],
        out: &BufferRef,
        oo: &[u64],
    ) {
        self.encode_mg(e, x, xo, out, oo, None)
    }
    /// `gate` (R51 S2): (indirect-args buffer, offset of local token t's (tgs, 1) dispatch or None = direct); the shared
    /// scan / per-token stages of token t run only when token t is active (the scan: when token 0 of the call is)
    pub fn encode_mg(
        &self,
        e: &ComputeCommandEncoderRef,
        x: &BufferRef,
        xo: &[u64],
        out: &BufferRef,
        oo: &[u64],
        gate: Option<(&BufferRef, &dyn Fn(usize, usize) -> Option<u64>)>,
    ) {
        let m = xo.len();
        assert!(m == oo.len() && (m == 1 || (m <= MMAX_LM && !self.obc)));
        assert!(m <= mmax_lm(), "lmf1: callers chunk by mmax_lm()");
        let ig = |t: usize, tgs: usize| -> Option<(&BufferRef, u64)> {
            gate.and_then(|(b, f)| f(t, tgs).map(|o| (b, o)))
        };
        for t in 0..m {
            self.go_g(
                e,
                "k_had128",
                &[(x, xo[t]), (&self.sgn, 0), (&self.xh, (4 * D * t) as u64)],
                G128,
                64,
                ig(t, G128),
            );
        }
        let scan = if m > 1 {
            format!("k_frt1_scan_m{m}")
        } else if self.obc {
            "k_frt1_scan_obc".into()
        } else {
            "k_frt1_scan".into()
        };
        // Q38_DYN_DUAL: gate(usize::MAX, n) = the "active M <= 3" gate: the M = 3 scan there, the M scan when > 3
        let lo = if m > 3 {
            gate.and_then(|(b, f)| f(usize::MAX, NTG_SCAN).map(|o| (b, o)))
        } else {
            None
        };
        let sb: [(&BufferRef, u64); 5] = [
            (&self.p4, 0),
            (&self.s, 0),
            (&self.xh, 0),
            (&self.scores, 0),
            (&self.mm, 0),
        ];
        if let Some(l) = lo {
            self.go_g(e, "k_frt1_scan_m3", &sb, NTG_SCAN, 256, Some(l));
            self.go_g(e, &scan, &sb, NTG_SCAN, 256, ig(3, NTG_SCAN));
        } else {
            self.go_g(e, &scan, &sb, NTG_SCAN, 256, ig(0, NTG_SCAN));
        }
        for t in 0..m {
            let k = &self.tk[t];
            let (so, mo) = ((4 * V * t) as u64, (8 * NTG_SCAN * t) as u64);
            self.go_g(
                e,
                "k_stats",
                &[(&self.mm, mo), (&k.meta, 0), (&k.hist, 0), (&k.cnt, 0)],
                1,
                256,
                ig(t, 1),
            );
            self.go_g(
                e,
                "k_hist",
                &[(&self.scores, so), (&k.meta, 0), (&k.hist, 0)],
                NTG_HIST,
                256,
                ig(t, NTG_HIST),
            );
            self.go_g(
                e,
                "k_cutoff",
                &[(&k.hist, 0), (&k.cut, 0)],
                1,
                256,
                ig(t, 1),
            );
            self.go_g(
                e,
                "k_compact",
                &[
                    (&self.scores, so),
                    (&k.meta, 0),
                    (&k.cut, 0),
                    (&k.cnt, 0),
                    (&k.cand, 0),
                ],
                NTG_HIST,
                256,
                ig(t, NTG_HIST),
            );
            self.go_g(
                e,
                "k_aff8_rescore",
                &[
                    (&self.lm_q, 0),
                    (&self.lm_sb, 0),
                    (x, xo[t]),
                    (&k.cand, 0),
                    (&k.topl, 0),
                    (&k.tgv, 0),
                    (&k.tgr, 0),
                ],
                NRS,
                256,
                ig(t, NRS),
            );
            let n = NRS as u32;
            crate::eng::bar(e);
            e.set_compute_pipeline_state(&self.ps["k_argmax_final"]);
            for (i, (b, o)) in [(&*k.tgv, 0u64), (&*k.tgr, 0), (out, oo[t]), (&*k.oval, 0)]
                .iter()
                .enumerate()
            {
                e.set_buffer(i as u64, Some(b), *o);
            }
            e.set_bytes(4, 4, &n as *const u32 as *const _);
            match ig(t, 1) {
                Some((ib, o)) => e.dispatch_thread_groups_indirect(ib, o, MTLSize::new(256, 1, 1)),
                None => e.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(256, 1, 1)),
            }
        }
    }
}
