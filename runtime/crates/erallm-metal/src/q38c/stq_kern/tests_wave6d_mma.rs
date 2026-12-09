//! 0-GPU lane-level CPU models for ADR-0003 Metal Wave 6D: `k_stq_k6_smat_w6d` vs `k_stq_k6_mma_pf` and
//! `k_stq_{egu,edn}_smat_w6d` vs the Wave 6A `k_stq_{egu,edn}_mma_h_m32_w6`, bit-for-bit (same FP32 accumulation
//! order per stored element, same epilogue arithmetic), plus row-read bounds and naive-GEMM sanity. The MSL index
//! expressions the models mirror are pinned by `wave6d_msl_matches_lane_models`.

use super::msl_wave6d_smat::*;
use super::*;

type Mat = [f32; 64];

struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        // FP16-representable values in [-2, 2).
        (((self.0 >> 40) as u32 % 4096) as f32 - 2048.0) / 1024.0
    }
}

/// `(fm, fn)` of `lane`: thread element 0 at (row fm, col fn), element 1 at (fm, fn + 1) (MSL mapping).
fn lane_fm_fn(lane: usize) -> (usize, usize) {
    let qid = lane >> 2;
    (
        (qid & 4) + ((lane >> 1) & 3),
        (qid & 2) * 2 + (lane & 1) * 2,
    )
}

fn mma8(c: &mut Mat, a: &Mat, b: &Mat) {
    for i in 0..8 {
        for j in 0..8 {
            let mut acc = c[i * 8 + j];
            for k in 0..8 {
                acc += a[i * 8 + k] * b[k * 8 + j];
            }
            c[i * 8 + j] = acc;
        }
    }
}

/// CPU mirror of MSL `stq_h128_simd` (lane `l` holds `v[l], v[l + 32], v[l + 64], v[l + 96]`).
fn h128(v: &[f32]) -> [f32; 128] {
    let mut r = [[0f32; 4]; 32];
    for (l, x) in r.iter_mut().enumerate() {
        *x = [v[l], v[l + 32], v[l + 64], v[l + 96]];
    }
    let mut bit = 1;
    while bit <= 16 {
        let p = r;
        for (l, x) in r.iter_mut().enumerate() {
            for i in 0..4 {
                let q = p[l ^ bit][i];
                x[i] = if l & bit == 0 { x[i] + q } else { q - x[i] };
            }
        }
        bit <<= 1;
    }
    let c = 0.088_388_35_f32;
    let mut out = [0f32; 128];
    for (l, x) in r.iter().enumerate() {
        let (s0, s1, s2, s3) = (x[0] + x[1], x[0] - x[1], x[2] + x[3], x[2] - x[3]);
        out[l] = (s0 + s2) * c;
        out[l + 32] = (s1 + s3) * c;
        out[l + 64] = (s0 - s2) * c;
        out[l + 96] = (s1 - s3) * c;
    }
    out
}

/// Row-major activations with read tracking (`lo..hi` = the rows a TG / tile may read).
struct X {
    k: usize,
    rows: Vec<f32>,
    reads: std::cell::RefCell<Vec<usize>>,
}
impl X {
    fn at(&self, row: usize, k: usize) -> f32 {
        self.reads.borrow_mut().push(row);
        self.rows[row * self.k + k]
    }
}

/// Weight fragment of output col block `c0..c0 + 8`, K block `k0..k0 + 8` (a(row = col, k)), built lane by lane.
fn a_frag(w: &[f32], k: usize, c0: usize, k0: usize) -> Mat {
    let mut a = [0f32; 64];
    for lane in 0..32 {
        let (fm, fn_) = lane_fm_fn(lane);
        for e in 0..2 {
            a[fm * 8 + fn_ + e] = w[(c0 + fm) * k + k0 + fn_ + e];
        }
    }
    a
}

/// b(k, tok) built lane by lane: element e of `lane` = x[row(fn + e)][k0 + fm].
fn b_lane(x: &X, k0: usize, row: impl Fn(usize) -> Option<usize>) -> Mat {
    let mut b = [0f32; 64];
    for lane in 0..32 {
        let (fm, fn_) = lane_fm_fn(lane);
        for e in 0..2 {
            if let Some(r) = row(fn_ + e) {
                b[fm * 8 + fn_ + e] = x.at(r, k0 + fm);
            }
        }
    }
    b
}

/// Lane-ordered accumulator element visit: `(tok, col_in_block, value)`.
fn acc_elems(acc: &Mat) -> impl Iterator<Item = (usize, usize, f32)> + '_ {
    (0..32).flat_map(move |lane| {
        let (fm, fn_) = lane_fm_fn(lane);
        (0..2).map(move |e| (fn_ + e, fm, acc[fm * 8 + fn_ + e]))
    })
}

struct K6Case {
    it: usize,
    ot: usize,
    m_tot: usize,
    y_stride: usize,
    y_col_off: usize,
    flags: u32,
}

/// Write row `row` of the fused epilogue: `y[row][y_col_off + col0 + c] = H128(v)[c] * svh[col0 + c]`.
fn k6_fused_row(y: &mut [f32], c: &K6Case, svh: &[f32], v: &[f32], row: usize, col0: usize) {
    let h = h128(v);
    for (i, hv) in h.iter().enumerate() {
        y[row * c.y_stride + c.y_col_off + col0 + i] = hv * svh[col0 + i];
    }
}

/// Baseline `k_stq_k6_mma_pf`: 8 SGs x 16 cols, `acc_{nb}_{mb}` (nb < 2, mb < 4), clamped staged rows, 4352 B TG.
fn k6_mma_pf(c: &K6Case, w: &[f32], x: &X, svh: &[f32]) -> Vec<f32> {
    let k = c.it * 16;
    let mut y = vec![-7.0f32; c.m_tot * c.y_stride];
    for blk_n in 0..c.ot / 8 {
        for m0 in (0..c.m_tot).step_by(32) {
            let m_tile = (c.m_tot - m0).min(32);
            let col0 = blk_n * 128;
            let mut accs = vec![[[[0f32; 64]; 4]; 2]; 8];
            for (sg, acc) in accs.iter_mut().enumerate() {
                let ccol = col0 + sg * 16;
                for tk in 0..c.it {
                    for mb in 0..4 {
                        let row = |t: usize| Some(m0 + (mb * 8 + t).min(m_tile - 1));
                        let b0 = b_lane(x, tk * 16, row);
                        let b1 = b_lane(x, tk * 16 + 8, row);
                        for (nb, a) in acc.iter_mut().enumerate() {
                            mma8(&mut a[mb], &a_frag(w, k, ccol + nb * 8, tk * 16), &b0);
                            mma8(&mut a[mb], &a_frag(w, k, ccol + nb * 8, tk * 16 + 8), &b1);
                        }
                    }
                }
            }
            if c.flags & 1 != 0 {
                for mb in 0..4 {
                    if mb * 8 >= m_tile {
                        continue;
                    }
                    let mc = (m_tile - mb * 8).min(8);
                    let mut smem = vec![f32::NAN; 8 * 128];
                    for (sg, acc) in accs.iter().enumerate() {
                        for (nb, a) in acc.iter().enumerate() {
                            for (tok, fm, v) in acc_elems(&a[mb]) {
                                if tok < mc {
                                    smem[tok * 128 + sg * 16 + nb * 8 + fm] = v * 4096.0;
                                }
                            }
                        }
                    }
                    for sg in 0..mc {
                        let v = &smem[sg * 128..sg * 128 + 128];
                        k6_fused_row(&mut y, c, svh, v, m0 + mb * 8 + sg, col0);
                    }
                }
            } else {
                for (sg, acc) in accs.iter().enumerate() {
                    for (nb, a) in acc.iter().enumerate() {
                        for (mb, am) in a.iter().enumerate() {
                            for (tok, fm, v) in acc_elems(am) {
                                if mb * 8 + tok < m_tile {
                                    let col = c.y_col_off + col0 + sg * 16 + nb * 8 + fm;
                                    y[(m0 + mb * 8 + tok) * c.y_stride + col] = v * 4096.0;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    y
}

/// `stq_w6d_mma_step` row map of block `mb` / token `t` (`live` = m_tile or cnt): unclamped for `mb < MB_R - 1`,
/// `min((MB_R - 1) * 8 + t, live - 1)` for the last block.
fn smat_row(mb: usize, mb_r: usize, t: usize, live: usize) -> usize {
    if mb + 1 < mb_r {
        let r = mb * 8 + t;
        assert!(r < live, "unclamped SMAT row {r} >= {live}");
        r
    } else {
        ((mb_r - 1) * 8 + t).min(live - 1)
    }
}

/// Wave 6E-2 `k_stq_k6_smat_w6d`: 8 SGs x 16 cols (tile blk_n * 8 + sg) x 64 tokens, `acc[2][MB_R]`, `b0` / `b1`
/// streamed per 8-row block, 4096 B epilogue with one row per SG.
fn k6_smat(c: &K6Case, w: &[f32], x: &X, svh: &[f32]) -> Vec<f32> {
    let k = c.it * 16;
    let mut y = vec![-7.0f32; c.m_tot * c.y_stride];
    for blk_n in 0..c.ot / 8 {
        for m0 in (0..c.m_tot).step_by(W6D_K6_MTILE) {
            let m_tile = (c.m_tot - m0).min(W6D_K6_MTILE);
            let mb_r = w6d_mb_r(m_tile);
            assert_eq!(mb_r, ((m_tile - 1) >> 3) + 1);
            assert!((1..=8).contains(&mb_r));
            let col0 = blk_n * 128;
            let mut accs = vec![vec![vec![[0f32; 64]; mb_r]; 2]; 8];
            for (sg, acc) in accs.iter_mut().enumerate() {
                for tk in 0..c.it {
                    // a[nb][kb] of tile blk_n * 8 + sg: p_j -> a[j >> 1][j & 1], cols col0 + sg * 16 + nb * 8.
                    let a = |nb: usize, kb: usize| {
                        a_frag(w, k, col0 + sg * 16 + nb * 8, tk * 16 + kb * 8)
                    };
                    for mb in 0..mb_r {
                        let row = |t: usize| Some(m0 + smat_row(mb, mb_r, t, m_tile));
                        let (b0, b1) = (b_lane(x, tk * 16, row), b_lane(x, tk * 16 + 8, row));
                        for (nb, an) in acc.iter_mut().enumerate() {
                            mma8(&mut an[mb], &a(nb, 0), &b0);
                        }
                        for (nb, an) in acc.iter_mut().enumerate() {
                            mma8(&mut an[mb], &a(nb, 1), &b1);
                        }
                    }
                }
            }
            if c.flags & 1 != 0 {
                for mb in 0..mb_r {
                    let mc = (m_tile - mb * 8).min(8);
                    let mut sm = vec![f32::NAN; 8 * 128];
                    for (sg, acc) in accs.iter().enumerate() {
                        for (nb, an) in acc.iter().enumerate() {
                            for (tok, fm, v) in acc_elems(&an[mb]) {
                                sm[tok * 128 + sg * 16 + nb * 8 + fm] = v * 4096.0;
                            }
                        }
                    }
                    for r in (0..8).filter(|&sg| sg < mc) {
                        let v = &sm[r * 128..r * 128 + 128];
                        k6_fused_row(&mut y, c, svh, v, m0 + mb * 8 + r, col0);
                    }
                }
            } else {
                for (sg, acc) in accs.iter().enumerate() {
                    for (nb, an) in acc.iter().enumerate() {
                        let oc = c.y_col_off + col0 + sg * 16 + nb * 8;
                        for (mb, am) in an.iter().enumerate() {
                            for (tok, fm, v) in acc_elems(am) {
                                if mb * 8 + tok < m_tile {
                                    y[(m0 + mb * 8 + tok) * c.y_stride + oc + fm] = v * 4096.0;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    y
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn wave6d_k6_smat_lane_model_matches_k6_mma_pf_bitwise() {
    let mut r = Rng(0x6D);
    let (it, ot) = (3usize, 16usize);
    let k = it * 16;
    let w: Vec<f32> = (0..ot * 16 * k).map(|_| r.f()).collect();
    let svh: Vec<f32> = (0..ot * 16).map(|_| r.f()).collect();
    for m_tile in [
        1usize, 7, 8, 9, 16, 17, 25, 31, 32, 33, 40, 41, 48, 49, 56, 57, 63, 64,
    ] {
        for m_tot in [m_tile, 64 + m_tile] {
            for flags in [0u32, 1] {
                let c = K6Case {
                    it,
                    ot,
                    m_tot,
                    y_stride: ot * 16 + 40,
                    y_col_off: 20,
                    flags,
                };
                let x = X {
                    k,
                    rows: (0..m_tot * k).map(|_| r.f()).collect(),
                    reads: Default::default(),
                };
                let base = k6_mma_pf(&c, &w, &x, &svh);
                x.reads.take();
                let got = k6_smat(&c, &w, &x, &svh);
                assert!(x.reads.take().iter().all(|&p| p < m_tot), "read past M_tot");
                assert_eq!(
                    bits(&got),
                    bits(&base),
                    "m_tile={m_tile} M={m_tot} flags={flags}"
                );
                let n = ot * 16;
                let written = got.iter().filter(|v| **v != -7.0).count();
                assert_eq!(written, m_tot * n, "m_tile={m_tile}: every (row, col) once");
                if flags == 0 {
                    for t in 0..m_tot {
                        for col in 0..n {
                            let want: f32 = 4096.0
                                * (0..k)
                                    .map(|i| w[col * k + i] * x.rows[t * k + i])
                                    .sum::<f32>();
                            let v = got[t * c.y_stride + c.y_col_off + col];
                            assert!(
                                (v - want).abs() <= 1e-2 * (1.0 + want.abs()),
                                "{v} vs {want}"
                            );
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// MoE: k_stq_{egu,edn}_smat_w6d vs Wave 6A k_stq_{egu,edn}_mma_h_m32_w6
// ---------------------------------------------------------------------------------------------------------------

const MK: usize = 64;
const TOPK: usize = 8;

/// Epilogue of one sorted row `t` (both kernels): `out[ob + c] = (H128(sm[t] * 4096) * rsc)[c] * svh[c]`.
fn moe_row(out: &mut [f32], v: &[f32], rsc: f32, svh: &[f32], slot: usize, egu: Option<usize>) {
    let v4: Vec<f32> = v.iter().map(|x| x * 4096.0).collect();
    let h = h128(&v4);
    let ob = match egu {
        Some(pass) => (slot * 2 + pass) * 128,
        None => ((slot / TOPK) * (TOPK + 1) + slot % TOPK) * 128,
    };
    for (c, hv) in h.iter().enumerate() {
        out[ob + c] = (hv * rsc) * svh[c];
    }
}

struct MoeIo<'a> {
    x: &'a X,
    w: &'a [f32],
    sc: &'a [f32],
    svh: &'a [f32],
    slots: &'a [usize],
    start: usize,
    cnt: usize,
    egu: Option<usize>,
}

/// Wave 6A `stq_w6_moe_mma` (full `simdgroup_load` / masked partial blocks, `acc[16]`) + 16 KiB spill + epilogue.
fn moe_w6a(io: &MoeIo<'_>, out: &mut [f32]) {
    let (x, cnt, start) = (io.x, io.cnt, io.start);
    let ntb = cnt.div_ceil(8);
    let mut sm = vec![f32::NAN; 32 * 128];
    for sg in 0..4 {
        let mut acc = [[0f32; 64]; 16];
        for kk in (0..MK).step_by(16) {
            let mut b = [[0f32; 64]; 8];
            for tb in 0..4 {
                let row = |t: usize| (tb * 8 + t < cnt).then_some(start + tb * 8 + t);
                if tb < ntb {
                    b[tb * 2] = b_lane(x, kk, row);
                    b[tb * 2 + 1] = b_lane(x, kk + 8, row);
                }
            }
            for ct in 0..2 {
                let a = |hf: usize, kh: usize| {
                    a_frag(io.w, MK, sg * 32 + ct * 16 + hf * 8, kk + kh * 8)
                };
                for tb in 0..ntb {
                    let (lo, hi) = (ct * 8 + tb, ct * 8 + 4 + tb);
                    mma8(&mut acc[lo], &a(0, 0), &b[tb * 2]);
                    mma8(&mut acc[lo], &a(0, 1), &b[tb * 2 + 1]);
                    mma8(&mut acc[hi], &a(1, 0), &b[tb * 2]);
                    mma8(&mut acc[hi], &a(1, 1), &b[tb * 2 + 1]);
                }
            }
        }
        for (i, a) in acc.iter().enumerate() {
            let (ct, hf, tb) = (i >> 3, (i >> 2) & 1, i & 3);
            if tb < ntb {
                for (tok, fm, v) in acc_elems(a) {
                    sm[(tb * 8 + tok) * 128 + sg * 32 + ct * 16 + hf * 8 + fm] = v;
                }
            }
        }
    }
    for sg in 0..4 {
        for t in (sg..cnt).step_by(4) {
            let v = &sm[t * 128..t * 128 + 128];
            moe_row(
                out,
                v,
                io.sc[start + t],
                io.svh,
                io.slots[start + t],
                io.egu,
            );
        }
    }
}

/// Wave 6G-2 `stq_w6d_moe_run<MB_R>` (8 SGs x 16 cols, MTILE = 64): clamped scalar loads, `acc[2][MB_R]`,
/// per-8-row 4096 B spill + 1-row-per-SG epilogue.
fn moe_w6d(io: &MoeIo<'_>, out: &mut [f32]) {
    let (x, cnt, start) = (io.x, io.cnt, io.start);
    let mb_r = w6d_mb_r(cnt);
    assert!((1..=8).contains(&mb_r) && 2 * mb_r <= 16);
    let mut accs = vec![vec![vec![[0f32; 64]; mb_r]; 2]; 8];
    for (sg, acc) in accs.iter_mut().enumerate() {
        for tk in 0..MK / 16 {
            let a = |nb: usize, kb: usize| a_frag(io.w, MK, sg * 16 + nb * 8, tk * 16 + kb * 8);
            let mut b = vec![[[0f32; 64]; 2]; mb_r];
            for (mb, bm) in b.iter_mut().enumerate() {
                let row = |t: usize| Some(start + smat_row(mb, mb_r, t, cnt));
                bm[0] = b_lane(x, tk * 16, row);
                bm[1] = b_lane(x, tk * 16 + 8, row);
            }
            for (mb, bm) in b.iter().enumerate() {
                for (kb, bk) in bm.iter().enumerate() {
                    for (nb, an) in acc.iter_mut().enumerate() {
                        mma8(&mut an[mb], &a(nb, kb), bk);
                    }
                }
            }
        }
    }
    for mb in 0..mb_r {
        let mc = (cnt - mb * 8).min(8);
        let mut sm = vec![f32::NAN; 8 * 128];
        for (sg, acc) in accs.iter().enumerate() {
            for (nb, an) in acc.iter().enumerate() {
                for (tok, fm, v) in acc_elems(&an[mb]) {
                    sm[tok * 128 + sg * 16 + nb * 8 + fm] = v * 1.0;
                }
            }
        }
        for r in (0..8).filter(|&sg| sg < mc) {
            let t = mb * 8 + r;
            let v = &sm[r * 128..r * 128 + 128];
            moe_row(
                out,
                v,
                io.sc[start + t],
                io.svh,
                io.slots[start + t],
                io.egu,
            );
        }
    }
}

#[test]
fn wave6d_moe_smat_lane_model_matches_wave6a_m32_bitwise() {
    let mut r = Rng(0x6D6D);
    let nslots = 8 * TOPK;
    let w: Vec<f32> = (0..128 * MK).map(|_| r.f()).collect();
    let svh: Vec<f32> = (0..128).map(|_| r.f()).collect();
    for cnt in [
        1usize, 7, 8, 9, 16, 17, 24, 25, 31, 32, 33, 40, 48, 56, 63, 64,
    ] {
        for egu in [Some(0usize), Some(1), None] {
            // Unaligned tile; rows outside [start, start + cnt) belong to other experts / pad (NaN-poisoned).
            let start = 5;
            let total = start + cnt + 64;
            let mut rows = vec![f32::NAN; total * MK];
            for v in &mut rows[start * MK..(start + cnt) * MK] {
                *v = r.f();
            }
            let x = X {
                k: MK,
                rows,
                reads: Default::default(),
            };
            let sc: Vec<f32> = (0..total).map(|i| 0.5 + i as f32 / 64.0).collect();
            let slots: Vec<usize> = (0..total).map(|i| (i * 13 + 7) % nslots).collect();
            let io = MoeIo {
                x: &x,
                w: &w,
                sc: &sc,
                svh: &svh,
                slots: &slots,
                start,
                cnt,
                egu,
            };
            let out_len = match egu {
                Some(_) => nslots * 2 * 128,
                None => (nslots / TOPK) * (TOPK + 1) * 128,
            };
            let mut o6a = vec![-7.0f32; out_len];
            for off in (0..cnt).step_by(32) {
                let sub = MoeIo {
                    start: start + off,
                    cnt: (cnt - off).min(32),
                    ..io
                };
                moe_w6a(&sub, &mut o6a);
            }
            x.reads.take();
            let mut o6d = vec![-7.0f32; out_len];
            moe_w6d(&io, &mut o6d);
            assert!(
                x.reads
                    .take()
                    .iter()
                    .all(|&p| p >= start && p < start + cnt),
                "cnt={cnt}: W6D read a row outside its tile"
            );
            assert_eq!(bits(&o6d), bits(&o6a), "cnt={cnt} egu={egu:?}: W6D != W6A");
            assert_eq!(o6d.iter().filter(|v| **v != -7.0).count(), cnt * 128);
            assert!(
                o6d.iter().all(|v| v.is_finite()),
                "cnt={cnt}: poisoned row leaked"
            );
            // Naive: same epilogue on exact dot products.
            let mut naive = vec![-7.0f32; out_len];
            for t in 0..cnt {
                let v: Vec<f32> = (0..128)
                    .map(|c| {
                        (0..MK)
                            .map(|i| w[c * MK + i] * x.rows[(start + t) * MK + i])
                            .sum()
                    })
                    .collect();
                moe_row(&mut naive, &v, sc[start + t], &svh, slots[start + t], egu);
            }
            for (a, b) in o6d.iter().zip(&naive) {
                assert!(
                    (a - b).abs() <= 2e-2 * (1.0 + b.abs()),
                    "cnt={cnt}: {a} vs {b}"
                );
            }
        }
    }
}

#[test]
fn wave6d_msl_matches_lane_models() {
    let src = wave6d_smat_library_src(&ModelCfg::qwen4_35b());
    for frag in [
        "const ushort fm = (qid & 4) + ((lane >> 1) & 3);",
        "const ushort fn = (qid & 2) * 2 + (lane & 1) * 2;",
        "const uint g = uint(fm) * 4u + uint(fn >> 1);",
        "const uint r0_last = min((MB_R - 1u) * 8u + uint(fn), m_tile - 1u) * K;",
        "const uint r1_last = min((MB_R - 1u) * 8u + uint(fn) + 1u, m_tile - 1u) * K;",
        "const uint r0_last = min((MB_R - 1u) * 8u + uint(fn), cnt - 1u) * K;",
        "const uint r1_last = min((MB_R - 1u) * 8u + uint(fn) + 1u, cnt - 1u) * K;",
        "const uint r0 = (mb + 1u < MB_R) ? (fn_off + mb * 8u * K) : r0_last;",
        "const uint r1 = (mb + 1u < MB_R) ? (r0 + K) : r1_last;",
        "b0.thread_elements()[0] = xk[r0];      b0.thread_elements()[1] = xk[r1];",
        "b1.thread_elements()[0] = xk[r0 + 8u]; b1.thread_elements()[1] = xk[r1 + 8u];",
        "for (uint nb = 0u; nb < NB; nb++) simdgroup_multiply_accumulate(acc[nb][mb], a[nb][0], b0, acc[nb][mb]);",
        "for (uint nb = 0u; nb < NB; nb++) simdgroup_multiply_accumulate(acc[nb][mb], a[nb][1], b1, acc[nb][mb]);",
        "a[2u * t][0].thread_elements()[0] = p0.x; a[2u * t][0].thread_elements()[1] = p0.y;",
        "a[2u * t][1].thread_elements()[0] = p1.x; a[2u * t][1].thread_elements()[1] = p1.y;",
        "a[2u * t + 1u][0].thread_elements()[0] = p2.x; a[2u * t + 1u][0].thread_elements()[1] = p2.y;",
        "a[2u * t + 1u][1].thread_elements()[0] = p3.x; a[2u * t + 1u][1].thread_elements()[1] = p3.y;",
        "const uint c = sg * (NB * 8u) + nb * 8u + uint(fm);",
        "sm[uint(fn) * 128u + c] = acc[nb][mb].thread_elements()[0] * scale;",
        "sm[(uint(fn) + 1u) * 128u + c] = acc[nb][mb].thread_elements()[1] * scale;",
        "const uint r = sg;",
        "const uint sg_col = sg * 16u;",
        "const uint m0 = tgp.y * STQ_W6D_K6_MTILE;",
        "const uint m_tile = min(STQ_W6D_K6_MTILE, M_tot - m0);",
        "const ulong ob = ulong(m0 + mb * 8u + r) * ulong(y_stride) + ulong(y_col_off + col0);",
        "const ulong oc = ulong(y_col_off + col0 + sg_col + nb * 8u + uint(fm));",
        "const device uint* wp = trellis + (blk_n * 8u + sg) * 48u;",
        "const device half* xr = x_prep + ulong(m0) * ulong(K) + ulong(fm);",
        "const ulong row_stride_w = ulong(OT) * 48ul;",
        "const device uint* wp = (const device uint*)(trellis_u16 + tr_base) + ulong(blk * 8u + sg) * ulong(N >> 1u);",
        "stq_w6d_spill<2u, MB_R>(sm, acc, mb, sg, fm, fn, 4096.0f);",
        "stq_w6d_spill<2u, MB_R>(sm, acc, mb, sg, fm, fn, 1.0f);",
        "const float4 h = stq_h128_simd(v, lane) * rsc;",
        "* 4096.0f;",
        "(ulong(pass) * ulong(slot_cap) + ulong(tile_start + t)) * STQ_I + col0",
        "((ulong(slot) * 2ul + pass) * STQ_I + col0)",
        ": ((ulong(slot / STQ_TOPK) * (STQ_TOPK + 1u) + slot % STQ_TOPK) * STQ_D + col0);",
        "device const float* xsc_p = xsc + ulong(pass) * xh_rows + tile.start;",
        "const uint slot = min(slot_p[t], slot_cap - 1u);",
        "const device half* xr = xh_gu + (ulong(pass) * xh_rows + tile.start) * STQ_D + uint(fm);",
        "const device half* xr = xh_dn + ulong(tile.start) * STQ_I + uint(fm);",
        "switch ((m_tile - 1u) >> 3u) {",
        "switch ((cnt - 1u) >> 3u) {",
    ] {
        assert!(src.contains(frag), "MSL drifted from the CPU lane model: {frag}");
    }
    for k in ["k_stq_egu_smat_w6d", "k_stq_edn_smat_w6d"] {
        let b = &src[src.find(&format!("kernel void {k}(")).unwrap()..];
        let b = &b[..b.find("\n}\n").unwrap()];
        assert_eq!(b.matches("tile.start,").count(), STQ_RATES.len(), "{k}");
    }
}
