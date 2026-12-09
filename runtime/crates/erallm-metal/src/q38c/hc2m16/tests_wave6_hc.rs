//! ADR-0003 Metal Wave 6C 0-GPU tests: a lane-exact CPU model of `k_hc_w6_wr_norm` / `k_hc_w6_down_h16` /
//! `k_hc_w6_up_h16` (fragment coordinates, clamped device `B` rows, MMA8 `Wp` decode of `mma8::repack`, byte-faithful
//! FP16 / FP32 views of the reused `Scr::n` / `Scr::part`) checked against an FP64 model of the `mma16.rs` HC math,
//! plus TG-memory bank maps and the offline `xcrun metal -Werror` compile of both presets.
use super::wave6_hc::{msl_for, MTILE, ROW_PASS, TG_SMEM_BYTES};
use super::wave6_hc_cfg::HcPfLayout;

// ---------- numeric helpers ----------

/// f32 -> IEEE binary16 bits, round to nearest even (MSL `half(x)`).
pub(super) fn f16_bits(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let man = b & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 112;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    let rne =
        |r: u32, rem: u32, half: u32| r + u32::from(rem > half || (rem == half && r & 1 == 1));
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let (m, sh) = (man | 0x80_0000, (14 - e) as u32);
        return sign | rne(m >> sh, m & ((1 << sh) - 1), 1 << (sh - 1)) as u16;
    }
    sign | rne(((e as u32) << 10) | (man >> 13), man & 0x1fff, 0x1000) as u16
}

pub(super) fn f16_f32(h: u16) -> f32 {
    let s = if h & 0x8000 != 0 { -1.0f32 } else { 1.0 };
    let (e, m) = (((h >> 10) & 0x1f) as i32, (h & 0x3ff) as f32);
    match e {
        0 => s * m * 2f32.powi(-24),
        31 if m == 0.0 => s * f32::INFINITY,
        31 => f32::NAN,
        _ => s * (1.0 + m / 1024.0) * 2f32.powi(e - 15),
    }
}

fn bff(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}
fn bf16(x: f32) -> u16 {
    (x.to_bits() >> 16) as u16
}
fn sgf(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}
fn siluf(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

struct Rng(u64);
impl Rng {
    fn u32(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as u32
    }
    fn f(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * (self.u32() as f32 / u32::MAX as f32)
    }
}

/// `simdgroup_matrix` 8x8 thread element coordinates `(fm, fn)` (elements `(fm, fn)`, `(fm, fn + 1)`).
pub(super) fn frag(lane: usize) -> (usize, usize) {
    let qid = lane / 4;
    ((qid & 4) + ((lane / 2) % 4), (qid & 2) * 2 + (lane % 2) * 2)
}

fn wh(b: &mut [u8], i: usize, v: u16) {
    b[2 * i..2 * i + 2].copy_from_slice(&v.to_le_bytes());
}
fn rh(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([b[2 * i], b[2 * i + 1]])
}
fn wf(b: &mut [u8], i: usize, v: f32) {
    b[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
}
fn rf(b: &[u8], i: usize) -> f32 {
    f32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap())
}

// ---------- model ----------

#[derive(Clone, Copy)]
struct Sh {
    fd: usize,
    low: usize,
}
impl Sh {
    fn fh(&self) -> usize {
        4 * self.fd
    }
    fn ngt(&self) -> usize {
        self.fh() / 64
    }
    fn ng(&self) -> usize {
        self.low / 64
    }
}

/// HC weights: logical codes / scale|bias rows plus the MMA8 `uint2` packing the loader produces (`hc_mma8`).
struct Wt {
    wn: Vec<u16>,
    wi: Vec<u16>,
    dq: Vec<u8>,
    dsb: Vec<u32>,
    uq: Vec<u8>,
    usb: Vec<u32>,
    dwp: Vec<[u32; 2]>,
    uwp: Vec<[u32; 2]>,
}

fn pack(q: &[u8], n: usize, k: usize) -> Vec<[u32; 2]> {
    crate::mma8::repack(q, n, k)
        .chunks_exact(8)
        .map(|c| {
            [
                u32::from_le_bytes(c[..4].try_into().unwrap()),
                u32::from_le_bytes(c[4..].try_into().unwrap()),
            ]
        })
        .collect()
}

fn sb_rows(r: &mut Rng, n: usize) -> Vec<u32> {
    (0..n)
        .map(|_| {
            let sc = r.f(0.001, 0.003);
            let bi = -127.5 * sc * r.f(0.8, 1.2);
            ((bf16(bi) as u32) << 16) | bf16(sc) as u32
        })
        .collect()
}

impl Wt {
    fn new(sh: Sh, seed: u64) -> Wt {
        let (fh, low) = (sh.fh(), sh.low);
        let mut r = Rng(seed);
        let dq: Vec<u8> = (0..low * fh).map(|_| r.u32() as u8).collect();
        let uq: Vec<u8> = (0..fh * low).map(|_| r.u32() as u8).collect();
        Wt {
            wn: (0..fh).map(|_| bf16(r.f(0.5, 1.5))).collect(),
            wi: (0..4 * fh).map(|_| bf16(r.f(-0.05, 0.05))).collect(),
            dsb: sb_rows(&mut r, low * sh.ngt()),
            usb: sb_rows(&mut r, fh * sh.ng()),
            dwp: pack(&dq, low, fh),
            uwp: pack(&uq, fh, low),
            dq,
            uq,
        }
    }
}

fn sbv(v: u32) -> (f32, f32) {
    (f32::from_bits(v << 16), f32::from_bits(v & 0xffff_0000))
}

/// FP64 model of the `mma16.rs` HC4 math (`k_stq_hc_write` + ND + MO), FP32 inputs, no FP16 rounding.
fn reference(
    sh: Sh,
    m: usize,
    wr: bool,
    h: &mut [f32],
    br: &[f32],
    inj: &mut [f32],
    w: &Wt,
) -> Vec<f32> {
    let (fd, fh, low, ngt, ng) = (sh.fd, sh.fh(), sh.low, sh.ngt(), sh.ng());
    let mut mixed = vec![0f32; m * fd];
    for t in 0..m {
        if wr {
            for k in 0..fh {
                h[t * fh + k] = h[t * fh + k] + br[t * fd + k % fd] * inj[t * 4 + k / fd];
            }
        }
        let mut x = vec![0f64; fh];
        for s in 0..4 {
            let ss: f64 = (0..fd)
                .map(|j| (h[t * fh + s * fd + j] as f64).powi(2))
                .sum();
            let inv = 1.0 / (ss / fd as f64 + 1e-6).sqrt();
            for j in 0..fd {
                let k = s * fd + j;
                x[k] = h[t * fh + k] as f64 * inv * bff(w.wn[k]) as f64;
            }
        }
        let dot = |q: &[u8], sb: &[u32], row: usize, xs: &[f64], k: usize, ngk: usize| -> f64 {
            (0..ngk)
                .map(|g| {
                    let (sc, bi) = sbv(sb[row * ngk + g]);
                    (g * 64..g * 64 + 64)
                        .map(|kk| (sc as f64 * q[row * k + kk] as f64 + bi as f64) * xs[kk])
                        .sum::<f64>()
                })
                .sum()
        };
        let mm: Vec<f64> = (0..low)
            .map(|r| siluf((dot(&w.dq, &w.dsb, r, &x, fh, ngt) * 0.25) as f32) as f64)
            .collect();
        for j in 0..fd {
            let a: f64 = (0..4)
                .map(|s| {
                    sgf(dot(&w.uq, &w.usb, s * fd + j, &mm, low, ng) as f32) as f64 * x[s * fd + j]
                })
                .sum();
            mixed[t * fd + j] = (a * 0.25) as f32;
        }
        for r in 0..4 {
            let b: f64 = (0..fh).map(|k| bff(w.wi[r * fh + k]) as f64 * x[k]).sum();
            inj[t * 4 + r] = 2.0 * sgf((b * 0.25) as f32);
        }
    }
    mixed
}

/// Scratch exactly as the kernels see it (`n`, `part` as raw bytes so FP16 / FP32 views alias like on the GPU).
struct Dev {
    h: Vec<f32>,
    br: Vec<f32>,
    inj: Vec<f32>,
    n: Vec<u8>,
    part: Vec<u8>,
    blk: Vec<f32>,
    mixed: Vec<f32>,
}

const SENT: f32 = 7777.0;

/// `k_hc_w6_wr_norm`, grid (4, M) x 256, cfg = (M, has_wr, xg_off_f32, 0).
fn k1(sh: Sh, m: usize, wr: bool, l: &HcPfLayout, d: &mut Dev, w: &Wt) {
    let (fd, fh, ngt) = (sh.fd, sh.fh(), sh.ngt());
    let (nch, ngd, xo) = (fd / 256, fd / 64, l.xg_down_off_f32() as usize);
    for t in 0..m {
        for s in 0..4 {
            let pi = if wr { d.inj[t * 4 + s] } else { 0.0 };
            let (mut v, mut wss) = (vec![0f32; fd], [0f32; 8]);
            for tid in 0..256 {
                for u in 0..nch {
                    let j = tid + 256 * u;
                    let mut x = d.h[t * fh + s * fd + j];
                    if wr {
                        x = x + d.br[t * fd + j] * pi;
                        d.h[t * fh + s * fd + j] = x;
                    }
                    v[j] = x;
                    wss[tid / 32] += x * x;
                }
            }
            let tot =
                ((wss[0] + wss[1]) + (wss[2] + wss[3])) + ((wss[4] + wss[5]) + (wss[6] + wss[7]));
            let inv = 1.0 / (tot / fd as f32 + 1e-6).sqrt();
            let (mut gs, mut ia) = (vec![[0f32; 8]; nch], [[0f32; 8]; 4]);
            for tid in 0..256 {
                for u in 0..nch {
                    let idx = s * fd + tid + 256 * u;
                    let xv = v[tid + 256 * u] * inv * bff(w.wn[idx]);
                    let hv = f16_bits(xv);
                    wh(&mut d.n, t * fh + idx, hv);
                    gs[u][tid / 32] += f16_f32(hv);
                    for (r, a) in ia.iter_mut().enumerate() {
                        a[tid / 32] += bff(w.wi[r * fh + idx]) * xv;
                    }
                }
            }
            for g in 0..ngd {
                let (u, ww) = (g >> 2, g & 3);
                wf(
                    &mut d.n,
                    xo + t * ngt + s * ngd + g,
                    gs[u][2 * ww] + gs[u][2 * ww + 1],
                );
            }
            for (r, p) in ia.iter().enumerate() {
                d.blk[(t * 4 + s) * 4 + r] =
                    ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
            }
        }
    }
}

type Acc = [[[f32; 64]; 4]; 4];

/// Clamped absolute token of SG column `col` (`0..32`, `8 b + fn + e`) for first SG token `base` (`tk{b}{e}`).
pub(super) fn tk_of(base: usize, col: usize, m_tot: usize) -> usize {
    (base + col).min(m_tot - 1)
}

/// `q += a x b` for row-major 8x8 tiles (`a[row][k]`, `b[k][col]`), FP32 sums of 8 products.
fn mm8(q: &mut [f32; 64], a: &[f32; 64], b: &[f32; 64]) {
    for r in 0..8 {
        for col in 0..8 {
            q[r * 8 + col] += (0..8).map(|k| a[r * 8 + k] * b[k * 8 + col]).sum::<f32>();
        }
    }
}

/// Operands of one projection: FP16 `src` rows of `ld` halves (raw bytes), MMA8 `wp`, scale|bias `wsb`, `nck` /
/// `ngk` 32-chunks / 64-groups per weight row.
struct SgOp<'a> {
    src: &'a [u8],
    ld: usize,
    wp: &'a [[u32; 2]],
    wsb: &'a [u32],
    nck: usize,
    ngk: usize,
}

/// One 64-K group `gg` of a SG exactly as `group()` emits it: `4 / rp` row passes, each unpacking `A` of `rp` row
/// tiles once per 8x8 sub-block for all 4 token tiles (`B` read at the clamped rows `tk(col)`), then
/// `C[i][b] = fma(sc, Q, fma(bi, xg, C))`.
fn sg_group(
    c: &mut Acc,
    o: &SgOp<'_>,
    (row0, gg, rp): (usize, usize, usize),
    tk: &dyn Fn(usize) -> usize,
    xg: &dyn Fn(usize) -> f32,
) {
    let t0 = row0 / 8;
    for pass in 0..4 / rp {
        let mut q = vec![[[0f32; 64]; 4]; rp];
        for cc in 0..2 {
            for j in 0..4 {
                let mut am = vec![[0f32; 64]; rp];
                for lane in 0..32 {
                    let (fm, fnn) = frag(lane);
                    for (ii, ai) in am.iter_mut().enumerate() {
                        let wv =
                            o.wp[((t0 + pass * rp + ii) * o.nck + gg * 2 + cc) * 32 + lane][j / 2];
                        let sh = 16 * (j % 2) as u32;
                        ai[fm * 8 + fnn] = ((wv >> sh) & 255) as f32;
                        ai[fm * 8 + fnn + 1] = ((wv >> (sh + 8)) & 255) as f32;
                    }
                }
                for b in 0..4 {
                    let mut bm = [0f32; 64];
                    for lane in 0..32 {
                        let (fm, fnn) = frag(lane);
                        for e in 0..2 {
                            let k = gg * 64 + fm + cc * 32 + j * 8;
                            bm[fm * 8 + fnn + e] =
                                f16_f32(rh(o.src, tk(8 * b + fnn + e) * o.ld + k));
                        }
                    }
                    for (qi, ai) in q.iter_mut().zip(&am) {
                        mm8(&mut qi[b], ai, &bm);
                    }
                }
            }
        }
        for lane in 0..32 {
            let (fm, fnn) = frag(lane);
            for (ii, qi) in q.iter().enumerate() {
                let i = pass * rp + ii;
                let (sc, bi) = sbv(o.wsb[(row0 + 8 * i + fm) * o.ngk + gg]);
                for b in 0..4 {
                    for e in 0..2 {
                        let col = fnn + e;
                        let x = xg(tk(8 * b + col));
                        let cv = &mut c[i][b][fm * 8 + col];
                        *cv = sc.mul_add(qi[b][fm * 8 + col], bi.mul_add(x, *cv));
                    }
                }
            }
        }
    }
}

/// Epilogue store of token tiles `bs` with the `rsw` row swizzle (`slot` first token row, `rows` per token).
pub(super) fn sm_index(
    lane: usize,
    bl: usize,
    i: usize,
    e: usize,
    (slot, rows, rb): (usize, usize, usize),
) -> usize {
    let (fm, fnn) = frag(lane);
    (slot + 8 * bl + fnn + e) * rows + ((rb + 8 * i + fm) ^ ((fnn >> 1) << 3))
}

fn sm_store(sm: &mut [f32], c: &Acc, bs: &[usize], geo: (usize, usize, usize)) {
    for lane in 0..32 {
        let (fm, fnn) = frag(lane);
        for (bl, &b) in bs.iter().enumerate() {
            for i in 0..4 {
                for e in 0..2 {
                    sm[sm_index(lane, bl, i, e, geo)] = c[i][b][fm * 8 + fnn + e];
                }
            }
        }
    }
}

/// `k_hc_w6_down_h16`, grid (FLOW / 64, ceil(M / 64)) x 128: SG = (token group `sg >> 1`, row group `sg & 1`).
fn k2(sh: Sh, m: usize, l: &HcPfLayout, d: &mut Dev, w: &Wt, rp: usize) {
    let (fh, low, ngt, ng) = (sh.fh(), sh.low, sh.ngt(), sh.ng());
    let (xd, xu) = ((l.xg_down_off / 4) as usize, (l.xg_up_off / 4) as usize);
    for c0 in (0..m).step_by(MTILE) {
        let mm = (m - c0).min(MTILE);
        for gx in 0..low / 64 {
            let mut c = vec![[[[0f32; 64]; 4]; 4]; 4];
            let n = &d.n;
            let o = SgOp {
                src: n,
                ld: fh,
                wp: &w.dwp,
                wsb: &w.dsb,
                nck: fh / 32,
                ngk: ngt,
            };
            for (sg, cs) in c.iter_mut().enumerate() {
                let (mgi, rn) = (sg >> 1, (sg & 1) * 32);
                if mgi * 32 >= mm {
                    continue;
                }
                let tk = |col: usize| tk_of(c0 + mgi * 32, col, m);
                for gg in 0..ngt {
                    let xg = |t: usize| rf(n, xd + t * ngt + gg);
                    sg_group(cs, &o, (gx * 64 + rn, gg, rp), &tk, &xg);
                }
            }
            for mp in 0..2 {
                if mp * 32 >= mm {
                    break;
                }
                let mut sm = vec![f32::NAN; TG_SMEM_BYTES / 4];
                for (sg, cs) in c.iter().enumerate().filter(|(sg, _)| sg >> 1 == mp) {
                    sm_store(&mut sm, cs, &[0, 1, 2, 3], (0, 64, (sg & 1) * 32));
                }
                for u in 0..16 {
                    for warp in 0..4 {
                        let e0 = warp * 32 + 128 * u;
                        let t = mp * 32 + (e0 >> 6);
                        if t >= mm {
                            continue;
                        }
                        let mut gsum = 0f32;
                        for e in e0..e0 + 32 {
                            let (tl, r) = (e >> 6, e & 63);
                            let v = sm[tl * 64 + (r ^ (((tl >> 1) & 3) << 3))];
                            let hv = f16_bits(siluf(v * 0.25));
                            wh(&mut d.part, (c0 + t) * low + gx * 64 + r, hv);
                            gsum += f16_f32(hv);
                        }
                        let o = xu + ((c0 + t) * ng + gx) * 2 + ((e0 & 63) >> 5);
                        wf(&mut d.part, o, gsum);
                    }
                }
            }
        }
    }
}

/// `k_hc_w6_up_h16`, grid (FD / 32, ceil(M / 64)) x 256: SG = (token group `sg >> 2`, stream `sg & 3`).
fn k3(sh: Sh, m: usize, l: &HcPfLayout, d: &mut Dev, w: &Wt, rp: usize) {
    let (fd, fh, low, ng) = (sh.fd, sh.fh(), sh.low, sh.ng());
    let xu = (l.xg_up_off / 4) as usize;
    for c0 in (0..m).step_by(MTILE) {
        let mm = (m - c0).min(MTILE);
        for gx in 0..fd / 32 {
            let mut c = vec![[[[0f32; 64]; 4]; 4]; 8];
            let part = &d.part;
            let o = SgOp {
                src: part,
                ld: low,
                wp: &w.uwp,
                wsb: &w.usb,
                nck: low / 32,
                ngk: ng,
            };
            for (sg, cs) in c.iter_mut().enumerate() {
                let (mgi, st) = (sg >> 2, sg & 3);
                if mgi * 32 >= mm {
                    continue;
                }
                let tk = |col: usize| tk_of(c0 + mgi * 32, col, m);
                for gg in 0..ng {
                    let xg = |t: usize| {
                        rf(part, xu + (t * ng + gg) * 2) + rf(part, xu + (t * ng + gg) * 2 + 1)
                    };
                    sg_group(cs, &o, (st * fd + gx * 32, gg, rp), &tk, &xg);
                }
            }
            for mp in 0..4 {
                if mp * 16 >= mm {
                    break;
                }
                let mut sm = vec![f32::NAN; TG_SMEM_BYTES / 4];
                let bs: &[usize] = if mp & 1 == 0 { &[0, 1] } else { &[2, 3] };
                for (sg, cs) in c.iter().enumerate().filter(|(sg, _)| sg >> 2 == mp >> 1) {
                    sm_store(&mut sm, cs, bs, ((sg & 3) * 16, 32, 0));
                }
                for e in 0..512 {
                    let (tl, rr) = (e >> 5, e & 31);
                    let t = mp * 16 + tl;
                    if t < mm {
                        let rs = rr ^ (((tl >> 1) & 3) << 3);
                        let j = gx * 32 + rr;
                        let mut a = 0f32;
                        for q in 0..4 {
                            a += sgf(sm[(q * 16 + tl) * 32 + rs])
                                * f16_f32(rh(&d.n, (c0 + t) * fh + q * fd + j));
                        }
                        d.mixed[(c0 + t) * fd + j] = a * 0.25;
                    }
                }
            }
            if gx == 0 {
                for tid in 0..mm * 4 {
                    let (t, r) = (c0 + (tid >> 2), tid & 3);
                    let b = &d.blk;
                    let s = (b[t * 16 + r] + b[(t * 4 + 1) * 4 + r])
                        + (b[(t * 4 + 2) * 4 + r] + b[(t * 4 + 3) * 4 + r]);
                    d.inj[t * 4 + r] = 2.0 * sgf(s * 0.25);
                }
            }
        }
    }
}

fn rel(a: &[f32], r: &[f32]) -> f32 {
    let mx = r.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
    a.iter().zip(r).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / mx
}

/// Run the 3-kernel chain (`rp` row tiles per `A` pass) on `rows` allocated rows (`m` active), check it against
/// [`reference`], and return the device `mixed` / `inj`.
fn run_case(sh: Sh, m: usize, wr: bool, w: &Wt, seed: u64, rp: usize) -> (Vec<f32>, Vec<f32>) {
    let (fd, fh, low) = (sh.fd, sh.fh(), sh.low);
    let rows = m.div_ceil(MTILE) * MTILE + 3;
    let mut r = Rng(seed);
    let mut h: Vec<f32> = (0..rows * fh).map(|_| r.f(-2.0, 2.0)).collect();
    h[m * fh..].fill(SENT);
    let br: Vec<f32> = (0..rows * fd).map(|_| r.f(-1.0, 1.0)).collect();
    let mut inj: Vec<f32> = (0..rows * 4).map(|_| r.f(0.2, 1.8)).collect();
    inj[m * 4..].fill(SENT);
    let l = HcPfLayout::new(fd, low, m);
    let mut d = Dev {
        h: h.clone(),
        br: br.clone(),
        inj: inj.clone(),
        n: vec![0xff; 4 * rows * fh],
        part: vec![0xff; 4 * rows * 16 * low],
        blk: vec![f32::NAN; rows * 4 * (fd / 256) * 4],
        mixed: vec![SENT; rows * fd],
    };
    let (mut rh0, mut rinj) = (h.clone(), inj.clone());
    let rmixed = reference(sh, m, wr, &mut rh0, &br, &mut rinj, w);
    k1(sh, m, wr, &l, &mut d, w);
    k2(sh, m, &l, &mut d, w, rp);
    k3(sh, m, &l, &mut d, w, rp);
    let tag = format!("fd={fd} low={low} M={m} wr={wr} rp={rp}");
    // h: bit-exact write-back (0 ULP vs `h + br * prev_inj`), untouched past M.
    assert!(
        d.h.iter()
            .zip(&rh0)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "{tag}: h"
    );
    assert!(
        d.h[m * fh..].iter().all(|&v| v == SENT),
        "{tag}: h rows >= M"
    );
    let (mx, ij) = (&d.mixed[..m * fd], &d.inj[..m * 4]);
    assert!(
        mx.iter().chain(ij).all(|v| v.is_finite()),
        "{tag}: non-finite output"
    );
    let (em, ei) = (rel(mx, &rmixed), rel(ij, &rinj[..m * 4]));
    assert!(
        em < 5e-3 && ei < 5e-3,
        "{tag}: rel err mixed {em:e} inj {ei:e}"
    );
    assert!(
        d.mixed[m * fd..].iter().all(|&v| v == SENT),
        "{tag}: mixed rows >= M"
    );
    assert!(
        d.inj[m * 4..].iter().all(|&v| v == SENT),
        "{tag}: inj rows >= M"
    );
    // FP16 + FP32 views stay inside their layout regions (0xff = never written).
    let n_used = [
        (0, 2 * m * fh),
        (l.xg_down_off as usize, l.n_bytes as usize),
    ];
    let p_used = [
        (0, 2 * m * low),
        (l.xg_up_off as usize, l.part_bytes as usize),
    ];
    for (buf, used, name) in [(&d.n, n_used, "n"), (&d.part, p_used, "part")] {
        for (i, &v) in buf.iter().enumerate() {
            let inside = used.iter().any(|&(a, b)| (a..b).contains(&i));
            assert!(
                inside || v == 0xff,
                "{tag}: `{name}` byte {i} written outside the layout"
            );
        }
    }
    (d.mixed, d.inj)
}

#[test]
fn wave6c_f16_helpers_round_to_nearest_even() {
    for (x, b) in [
        (1.0f32, 0x3c00u16),
        (-2.0, 0xc000),
        (65504.0, 0x7bff),
        (1e6, 0x7c00),
        (5.96e-8, 0x0001),
        (0.0, 0),
    ] {
        assert_eq!(f16_bits(x), b, "{x}");
    }
    assert_eq!(f16_bits(1.0 + 2f32.powi(-11)), 0x3c00, "tie to even");
    assert_eq!(
        f16_bits(1.0 + 3.0 * 2f32.powi(-11)),
        0x3c02,
        "tie to even (odd)"
    );
    for b in [0x3c00u16, 0x3555, 0xbbff, 0x0001, 0x03ff, 0x7bff] {
        assert_eq!(f16_bits(f16_f32(b)), b);
    }
}

#[test]
fn wave6c_cpu_model_matches_fp32_hc_math_on_tile_edges() {
    for (sh, seed) in [
        (Sh { fd: 256, low: 64 }, 11u64),
        (Sh { fd: 256, low: 192 }, 23),
    ] {
        let w = Wt::new(sh, seed);
        for m in [1usize, 2, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 129] {
            for wr in [false, true] {
                run_case(sh, m, wr, &w, seed * 1000 + m as u64 + wr as u64, ROW_PASS);
            }
        }
    }
}

#[test]
fn wave6c_cpu_model_matches_fp32_hc_math_at_model_shapes() {
    // qwen4-35b (d = 2048, low = 256) with the fused write; qwen3.8 (d = 2560, low = 320: 128 + 128 + 64 K windows).
    for (sh, m, wr) in [
        (Sh { fd: 2048, low: 256 }, 17usize, true),
        (Sh { fd: 2560, low: 320 }, 9, false),
    ] {
        let w = Wt::new(sh, 7 + m as u64);
        run_case(sh, m, wr, &w, 99 + m as u64, ROW_PASS);
    }
}

#[test]
fn wave6e3_row_pass_variants_are_bit_identical_and_match_reference() {
    // `rp` only regroups which `A` row tiles share a pass; every `Q` tile keeps the same (cc, j) accumulation
    // order, so rp = 1 / 2 / 4 must agree bit for bit (and each run is checked against the FP64 reference).
    let sh = Sh { fd: 256, low: 128 };
    let w = Wt::new(sh, 5);
    for m in [7usize, 33, 65] {
        let base = run_case(sh, m, true, &w, 300 + m as u64, ROW_PASS);
        for rp in [1usize, 2] {
            let got = run_case(sh, m, true, &w, 300 + m as u64, rp);
            let same =
                |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
            assert!(
                same(&got.0, &base.0) && same(&got.1, &base.1),
                "M={m} rp={rp}"
            );
        }
    }
}

/// Every lane address of one SIMD access in distinct banks (32 x 4 B) unless it is the same word (broadcast).
fn conflict_free(words: &[usize]) -> bool {
    (0..32).all(|bank| {
        let mut w: Vec<usize> = words.iter().copied().filter(|x| x % 32 == bank).collect();
        w.sort_unstable();
        w.dedup();
        w.len() <= 1
    })
}

#[test]
fn wave6c_epilogue_tiles_are_bank_conflict_free() {
    // Fragment stores: DOWN (4 token tiles x 64 rows, row groups 0 / 32), UP (2 tiles x 32 rows, stream slots).
    for (nb, geo) in [
        (4usize, (0usize, 64usize, 0usize)),
        (4, (0, 64, 32)),
        (2, (0, 32, 0)),
        (2, (48, 32, 0)),
    ] {
        for (bl, i, e) in
            (0..nb).flat_map(|bl| (0..4).flat_map(move |i| [0, 1].map(|e| (bl, i, e))))
        {
            let words: Vec<usize> = (0..32).map(|lane| sm_index(lane, bl, i, e, geo)).collect();
            assert!(conflict_free(&words), "store {geo:?} bl={bl} i={i} e={e}");
        }
    }
    // Row-contiguous reads of one token per warp (DOWN: 2 warps per 64-row token, UP: 1 warp per slot token).
    for rows in [64usize, 32] {
        for warp0 in (0..TG_SMEM_BYTES / 4).step_by(32) {
            let words: Vec<usize> = (warp0..warp0 + 32)
                .map(|e| {
                    let (tl, r) = (e / rows, e % rows);
                    tl * rows + (r ^ ((((tl % 16) >> 1) & 3) << 3))
                })
                .collect();
            assert!(conflict_free(&words), "read rows={rows} warp0={warp0}");
        }
    }
}

/// Offline `xcrun metal` with the `check_hygiene.sh` flags; `None` when the toolchain is absent.
pub(super) fn offline_compile(path: &std::path::Path) -> Option<(bool, String)> {
    let probe = std::process::Command::new("xcrun")
        .args(["-sdk", "macosx", "--find", "metal"])
        .output()
        .ok()?;
    if !probe.status.success() {
        return None;
    }
    let out = std::process::Command::new("xcrun")
        .args([
            "-sdk",
            "macosx",
            "metal",
            "-std=metal3.2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fno-fast-math",
        ])
        .arg("-c")
        .arg(path)
        .arg("-o")
        .arg(path.with_extension("air"))
        .output()
        .ok()?;
    Some((
        out.status.success(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    ))
}

#[test]
fn wave6c_library_compiles_offline_for_both_presets() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../target/ref_audit/wave6c_msl_test");
    std::fs::create_dir_all(&dir).unwrap();
    for (name, cfg) in [
        (
            "wave6_hc_35b.metal",
            crate::model_cfg::ModelCfg::qwen4_35b(),
        ),
        (
            "wave6_hc_38.metal",
            crate::model_cfg::ModelCfg::qwen38_125b(),
        ),
    ] {
        let path = dir.join(name);
        std::fs::write(&path, msl_for(cfg.d, cfg.hc_lr, cfg.eps)).unwrap();
        match offline_compile(&path) {
            None => eprintln!("note: xcrun metal unavailable; skipped offline compile of {name}"),
            Some((ok, stderr)) => assert!(ok && stderr.is_empty(), "{name}: {stderr}"),
        }
    }
}
