//! Layout pass: MLX affine matrices -> decode-friendly aligned planes (values unchanged, bit-exact).
//! - qs: row-major, 16-byte aligned rows; for 4-bit, nibbles inside each u32 are permuted so the low nibbles
//!   hold elements 0..3 and the high nibbles 4..7 (one AND + one shift yields two uchar4 in x order).
//! - sb: one u32 per (row, group) = scale_bf16 | bias_bf16 << 16 (one load per group instead of two).
use crate::st::QMat;

pub struct Packed {
    pub n: usize,
    pub k: usize,
    pub bits: usize,
    pub gs: usize,
    pub qs: Vec<u8>,
    pub sb: Vec<u32>,
}

pub fn pack(m: &QMat) -> Packed {
    let rb = m.k * m.bits / 8;
    assert!(rb % 16 == 0, "row bytes {rb} not a multiple of 16");
    let mut qs = m.q.to_vec();
    if m.bits == 4 {
        for w in qs.chunks_exact_mut(4) {
            let u = u32::from_le_bytes(w.try_into().unwrap());
            let mut lo = 0u32;
            let mut hi = 0u32;
            for j in 0..4 {
                lo |= ((u >> (4 * j)) & 0xf) << (8 * j);
                hi |= ((u >> (4 * (j + 4))) & 0xf) << (8 * j);
            }
            w.copy_from_slice(&(lo | (hi << 4)).to_le_bytes());
        }
    } else {
        assert_eq!(m.bits, 8)
    }
    let ng = m.n * m.k / m.gs;
    let sb = (0..ng)
        .map(|g| {
            u16::from_le_bytes([m.s[2 * g], m.s[2 * g + 1]]) as u32
                | (u16::from_le_bytes([m.b[2 * g], m.b[2 * g + 1]]) as u32) << 16
        })
        .collect();
    Packed {
        n: m.n,
        k: m.k,
        bits: m.bits,
        gs: m.gs,
        qs,
        sb,
    }
}

/// Fusion-by-layout: concatenate several matrices with the same K (and bits) along the rows, so one GEMV phase
/// computes all of them (e.g. GDN in_proj qkv | z | a | b -> 16480 rows; small a/b alone are launch/latency-bound).
pub fn concat_rows(ps: &[Packed]) -> Packed {
    let (k, bits, gs) = (ps[0].k, ps[0].bits, ps[0].gs);
    assert!(ps.iter().all(|p| p.k == k && p.bits == bits && p.gs == gs));
    Packed {
        n: ps.iter().map(|p| p.n).sum(),
        k,
        bits,
        gs,
        qs: ps.iter().flat_map(|p| p.qs.iter().copied()).collect(),
        sb: ps.iter().flat_map(|p| p.sb.iter().copied()).collect(),
    }
}

/// K-slicing: columns [c0, c0 + w) of every row as its own matrix (w a multiple of gs); slices are concatenated
/// slice-major in one buffer: slice s at qs offset s * n * w * bits / 8 and sb offset s * n * w / gs.
pub fn kslices(p: &Packed, w: usize) -> Packed {
    assert!(p.k % w == 0 && w % p.gs == 0);
    let (rb, sw, ng) = (p.k * p.bits / 8, w * p.bits / 8, p.k / p.gs);
    let (mut qs, mut sb) = (vec![], vec![]);
    for s in 0..p.k / w {
        for r in 0..p.n {
            qs.extend_from_slice(&p.qs[r * rb + s * sw..r * rb + (s + 1) * sw]);
            sb.extend_from_slice(&p.sb[r * ng + s * w / p.gs..r * ng + (s + 1) * w / p.gs]);
        }
    }
    Packed {
        n: p.n,
        k: w,
        bits: p.bits,
        gs: p.gs,
        qs,
        sb,
    }
}
