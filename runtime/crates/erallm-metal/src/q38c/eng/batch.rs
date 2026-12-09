use super::*;

/// q38c bgen: per-request decode state of one layer (the M = 1 identity-ctl step only touches S_fin and the cs pair)
/// (GDN layers: one pool per layer in Bat::gdn instead)
pub enum RLay {
    Gdn,
    Attn {
        kc: Buffer,
        vc: Buffer,
        ik: Buffer,
        ixr: Buffer,
    },
}
/// per GDN layer: S pool [B][48*128*128] fp32 and two conv-window pools [B][3*CH] (batched step j reads cs[j % 2], writes
/// cs[1 - j % 2]: every request advances one token per step, so the parity is the step's, not the position's)
pub struct GPool {
    pub s: Buffer,
    pub cs: [Buffer; 2],
}
pub fn gs_bytes() -> usize {
    crate::model_cfg::global_cfg().gdn_state_bytes()
}
pub fn gcs_bytes() -> usize {
    3 * crate::model_cfg::global_cfg().gdn_ch() * 4
}
#[allow(dead_code)]
pub const GS_BYTES: usize = 48 * 128 * 128 * 4;
#[allow(dead_code)]
pub const GCS_BYTES: usize = 3 * H * 4;
/// toks words per request (256-byte aligned regions)
pub fn btw() -> usize {
    nslot() + 64
}
/// q38c bgen: B concurrent M = 1 requests (request t = token t of every batched step); the control blocks are the
/// shared identity ctl of Scr (ctl[pos] = (pos, acc 1))
pub struct Bat {
    pub b: usize,
    pub toks: Buffer,
    pub stage: Buffer,
    pub ring: Buffer,
    pub st: Vec<Vec<RLay>>,
    pub gdn: Vec<Option<GPool>>,
    pub slots: Buffer,
    pub step: std::cell::Cell<usize>,
    /// Q38_BMOE grouped-MoE plan scratch: spans [160] x 16 B, pair_tok [160], pair_slot [160], n_active [1], egu / edn indirect args
    pub mp: [Buffer; 6],
    /// Q38_EIDLOG=1: every layer's routed expert ids of the step ([layer][B][10] u32, bkprof expert-overlap histogram)
    pub eidlog: Option<Buffer>,
    /// k_attn_step_bb: per layer (offset 256 B x layer index) and request t: {kc, vc} gpuAddress pairs
    pub kva: Buffer,
}
impl Bat {
    pub fn new(dev: &Device, b: usize, layers: &[Layer]) -> Bat {
        assert!(
            b >= 1 && b <= mscr() && (b <= 8 || b == bmax()),
            "bgen: B = {b}: B <= max(MMAX, Q38_BMAX), and B > 8 only as Q38_BMAX itself"
        );
        let st: Vec<Vec<RLay>> = (0..b)
            .map(|_| {
                layers
                    .iter()
                    .map(|l| match &l.mix {
                        Mix::Gdn { .. } => RLay::Gdn,
                        Mix::Attn { kc, vc, .. } => RLay::Attn {
                            kc: zbuf(dev, kc.length() as usize),
                            vc: zbuf(dev, vc.length() as usize),
                            ik: zbuf(dev, ik_bytes()),
                            ixr: zbuf(dev, IXR_BYTES),
                        },
                    })
                    .collect()
            })
            .collect();
        let cfg = crate::model_cfg::global_cfg();
        let (gs_b, gcs_b, h) = (gs_bytes(), gcs_bytes(), cfg.h());
        let gdn = layers
            .iter()
            .map(|l| match &l.mix {
                Mix::Gdn { sf, cs, .. } => {
                    assert!(sf.length() as usize == gs_b && cs[1].length() as usize == gcs_b);
                    Some(GPool {
                        s: zbuf(dev, b * gs_b),
                        cs: std::array::from_fn(|_| zbuf(dev, b * gcs_b)),
                    })
                }
                Mix::Attn { .. } => None,
            })
            .collect();
        let ids: Vec<u32> = (0..16u32).collect();
        let slots = dev.new_buffer_with_data(
            ids.as_ptr() as *const _,
            64,
            MTLResourceOptions::StorageModeShared,
        );
        let mp = [
            zbuf(dev, 160 * 16),
            zbuf(dev, 160 * 4),
            zbuf(dev, 160 * 4),
            zbuf(dev, 16),
            zbuf(dev, 16),
            zbuf(dev, 16),
        ];
        let eidlog = std::env::var("Q38_EIDLOG")
            .ok()
            .map(|_| zbuf(dev, layers.len() * b * cfg.topk * 4));
        let kva = zbuf(dev, layers.len() * 256);
        for (t, r) in st.iter().enumerate() {
            for (l, rl) in r.iter().enumerate() {
                if let RLay::Attn { kc, vc, .. } = rl {
                    unsafe {
                        let p = (kva.contents() as *mut u64).add(l * 32 + 2 * t);
                        *p = kc.gpu_address();
                        *p.add(1) = vc.gpu_address();
                    }
                }
            }
        }
        Bat {
            b,
            toks: zbuf(dev, 4 * b * btw()),
            stage: zbuf(dev, b * nslot() * ple_slot_bytes()),
            ring: zbuf(dev, b * 16 * h * 4),
            st,
            gdn,
            slots,
            step: std::cell::Cell::new(0),
            mp,
            eidlog,
            kva,
        }
    }
    fn bufs(&self) -> Vec<&Buffer> {
        let mut v = vec![&self.toks, &self.stage, &self.ring];
        for r in &self.st {
            for l in r {
                if let RLay::Attn { kc, vc, ik, ixr } = l {
                    v.push(kc);
                    v.push(vc);
                    v.push(ik);
                    v.push(ixr);
                }
            }
        }
        for g in self.gdn.iter().flatten() {
            v.push(&g.s);
            v.push(&g.cs[0]);
            v.push(&g.cs[1]);
        }
        v
    }
    /// dst <- this batch state (benchmark snapshot / restore of the prefilled slots)
    pub fn copy_to(&self, dst: &Bat) {
        for (a, b) in self.bufs().into_iter().zip(dst.bufs()) {
            assert_eq!(a.length(), b.length());
            unsafe {
                std::ptr::copy_nonoverlapping(
                    a.contents() as *const u8,
                    b.contents() as *mut u8,
                    a.length() as usize,
                )
            }
        }
    }
    pub fn tok_off(&self, t: usize) -> u64 {
        (4 * t * btw()) as u64
    }
    pub fn stage_off(&self, t: usize) -> u64 {
        (t * nslot() * ple_slot_bytes()) as u64
    }
    pub fn ring_off(&self, t: usize) -> u64 {
        (t * 16 * crate::model_cfg::global_cfg().h() * 4) as u64
    }
    /// request t's tokens (prompt + generated)
    pub fn toks_of(&self, t: usize, n: usize) -> Vec<u32> {
        unsafe {
            std::slice::from_raw_parts((self.toks.contents() as *const u32).add(t * btw()), n)
                .to_vec()
        }
    }
    /// slot t <- the single-stream state after prefilling a p-token prompt (toks[0..=p]: prompt + its first greedy token)
    pub fn load(&self, t: usize, s: &Scr, layers: &[Layer], p: usize) {
        let (gs_b, gcs_b, h) = (gs_bytes(), gcs_bytes(), crate::model_cfg::global_cfg().h());
        let cp = |src: &Buffer, dst: &Buffer, off: u64, n: usize| unsafe {
            std::ptr::copy_nonoverlapping(
                src.contents() as *const u8,
                (dst.contents() as *mut u8).add(off as usize),
                n,
            )
        };
        let all = |src: &Buffer, dst: &Buffer| {
            assert_eq!(src.length(), dst.length());
            cp(src, dst, 0, src.length() as usize)
        };
        cp(&s.toks, &self.toks, self.tok_off(t), 4 * (p + 1));
        cp(&s.ring, &self.ring, self.ring_off(t), 16 * h * 4);
        cp(
            &s.stage,
            &self.stage,
            self.stage_off(t),
            nslot() * ple_slot_bytes(),
        );
        for (l, rl) in layers.iter().zip(&self.st[t]) {
            match (&l.mix, rl) {
                (Mix::Gdn { sf, cs, .. }, RLay::Gdn) => {
                    // the last prefill step c = p - 1 wrote its final conv window to cs[2 (c % 2) + 1] -> pool 0 (bgen step 0)
                    let g = self.gdn[l.idx].as_ref().unwrap();
                    cp(sf, &g.s, (t * gs_b) as u64, gs_b);
                    cp(
                        &cs[2 * ((p - 1) % 2) + 1],
                        &g.cs[0],
                        (t * gcs_b) as u64,
                        gcs_b,
                    );
                }
                (
                    Mix::Attn {
                        kc, vc, ik, ixr, ..
                    },
                    RLay::Attn {
                        kc: dk,
                        vc: dv,
                        ik: dik,
                        ixr: dir,
                    },
                ) => {
                    all(kc, dk);
                    all(vc, dv);
                    all(ik, dik);
                    all(ixr, dir);
                }
                _ => unreachable!(),
            }
        }
    }
}

/// q38c bmtp (batched MTP Phase 1): request r's own copy of every buffer the single-stream M = 2 MTP verify step keeps
/// state in (toks, ctl blocks, PLE staging + ring, per GDN layer S checkpoint / final + the 4 conv windows, per attention
/// layer (+ the MTP layer, index 48) K / V / QSA keys). Stateful dispatches run per request with the single-stream M = 2
/// kernels on these buffers; stateless ones run once for the B x M tokens (columns independent) -> bit-identical per request
/// to its single-stream gen_mtp M = 2 (== plain greedy)
pub enum RSm {
    Gdn {
        sc: Buffer,
        sf: Buffer,
        cs: [Buffer; 4],
    },
    Attn {
        kc: Buffer,
        vc: Buffer,
        ik: Buffer,
        ixr: Buffer,
    },
}
pub struct ReqM {
    pub toks: Buffer,
    pub ctl: Buffer,
    pub stage: Buffer,
    pub ring: Buffer,
    pub lg: Buffer,
    pub lay: Vec<RSm>,
}
/// Q38_BMK (Phase 2a, default on): bmtp GDN / attention / indexer of the B requests in one dispatch per kernel (per token j
/// for attention) via `tab`: per layer (stride 1024 B) and request (row 64 B) the gpuAddress of its state buffers,
/// GDN {S_ck, S_fin, cs[0..4], ctl}, attention {kc, vc, ctl, ixr, ik}
pub fn bmk_on() -> bool {
    std::env::var("Q38_BMK").map(|v| v != "0").unwrap_or(true)
}
pub struct BatM {
    pub b: usize,
    pub m: usize,
    pub req: Vec<ReqM>,
    pub sp: Buffer,
    pub tab: Buffer,
}
impl BatM {
    /// `lays`: the main layers then the MTP layer (its idx 48 = position in `lays`)
    pub fn new(dev: &Device, b: usize, m: usize, s: &Scr, lays: &[&Layer], steps: usize) -> BatM {
        assert!(
            m == 2 && b * m <= mscr(),
            "bmtp: M = 2, B x M <= mscr() (set Q38_BMAX >= B x M)"
        );
        for (i, l) in lays.iter().enumerate() {
            assert_eq!(l.idx, i, "bmtp: layer index");
        }
        let z = |b: &Buffer| zbuf(dev, b.length() as usize);
        let req: Vec<ReqM> = (0..b)
            .map(|_| ReqM {
                toks: z(&s.toks),
                ctl: z(&s.ctl),
                stage: z(&s.stage),
                ring: z(&s.ring),
                lg: zbuf(dev, 4 * (steps + 1)),
                lay: lays
                    .iter()
                    .map(|l| match &l.mix {
                        Mix::Gdn { sc, sf, cs, .. } => RSm::Gdn {
                            sc: z(sc),
                            sf: z(sf),
                            cs: std::array::from_fn(|i| z(&cs[i])),
                        },
                        Mix::Attn {
                            kc, vc, ik, ixr, ..
                        } => RSm::Attn {
                            kc: z(kc),
                            vc: z(vc),
                            ik: z(ik),
                            ixr: z(ixr),
                        },
                    })
                    .collect(),
            })
            .collect();
        assert!(b <= 16, "bmtp: B <= 16 (table rows)");
        let tab = zbuf(dev, 1024 * lays.len());
        for (r, q) in req.iter().enumerate() {
            for (l, rl) in q.lay.iter().enumerate() {
                let row: [u64; 8] = match rl {
                    RSm::Gdn { sc, sf, cs } => [
                        sc.gpu_address(),
                        sf.gpu_address(),
                        cs[0].gpu_address(),
                        cs[1].gpu_address(),
                        cs[2].gpu_address(),
                        cs[3].gpu_address(),
                        q.ctl.gpu_address(),
                        0,
                    ],
                    RSm::Attn { kc, vc, ik, ixr } => [
                        kc.gpu_address(),
                        vc.gpu_address(),
                        q.ctl.gpu_address(),
                        ixr.gpu_address(),
                        ik.gpu_address(),
                        0,
                        0,
                        0,
                    ],
                };
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        row.as_ptr(),
                        (tab.contents() as *mut u64).add(128 * l + 8 * r),
                        8,
                    );
                }
            }
        }
        BatM {
            b,
            m,
            req,
            sp: zbuf(dev, 64 * b),
            tab,
        }
    }
    pub fn sp_off(&self, r: usize) -> u64 {
        (64 * r) as u64
    }
    /// request r <- the single-stream state after gen_mtp's prompt steps (toks[0..p + 2]: prompt, first greedy token, first draft)
    pub fn load(&self, r: usize, s: &Scr, lays: &[&Layer]) {
        let all = |src: &Buffer, dst: &Buffer| {
            assert_eq!(src.length(), dst.length());
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src.contents() as *const u8,
                    dst.contents() as *mut u8,
                    src.length() as usize,
                )
            }
        };
        let q = &self.req[r];
        all(&s.toks, &q.toks);
        all(&s.ctl, &q.ctl);
        all(&s.stage, &q.stage);
        all(&s.ring, &q.ring);
        for (l, rl) in lays.iter().zip(&q.lay) {
            match (&l.mix, rl) {
                (
                    Mix::Gdn { sc, sf, cs, .. },
                    RSm::Gdn {
                        sc: dsc,
                        sf: dsf,
                        cs: dcs,
                    },
                ) => {
                    all(sc, dsc);
                    all(sf, dsf);
                    for i in 0..4 {
                        all(&cs[i], &dcs[i]);
                    }
                }
                (
                    Mix::Attn {
                        kc, vc, ik, ixr, ..
                    },
                    RSm::Attn {
                        kc: dk,
                        vc: dv,
                        ik: dik,
                        ixr: dir,
                    },
                ) => {
                    all(kc, dk);
                    all(vc, dv);
                    all(ik, dik);
                    all(ixr, dir);
                }
                _ => unreachable!(),
            }
        }
    }
    pub fn toks_of(&self, r: usize, n: usize) -> Vec<u32> {
        unsafe { std::slice::from_raw_parts(self.req[r].toks.contents() as *const u32, n).to_vec() }
    }
}
