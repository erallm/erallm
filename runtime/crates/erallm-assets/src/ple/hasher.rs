//! Scalar helpers, pure-CPU `Q4PLES1\0` row reference decoder, and 16-head PLE n-gram hasher.

use erallm_format::{FormatError, Result};

use super::{Q4PLES1_FLAG_MEAN_FP8, Q4PLES1_FLAG_VALIN_UNIT_NORM};
use crate::trellis::{decode_hash_mask_w15, f16_to_f32};

/// Standard IEEE 802.3 CRC32 (matches Python `zlib.crc32(data) & 0xFFFFFFFF`).
pub fn ieee_crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
        }
    }
    !crc
}

/// Round `f32` to nearest-even BF16 `u16`.
#[inline]
pub fn f32_to_bf16_u16(x: f32) -> u16 {
    let u = x.to_bits();
    let rb = 0x7FFFu32 + ((u >> 16) & 1u32);
    (u.wrapping_add(rb) >> 16) as u16
}

/// Exact OCP FP8 E4M3FN (`1-4-3`, bias `7`, max `448.0`, `0x7F`/`0xFF` NaN -> `0.0`) decode to `f32`.
#[inline]
pub fn fp8_e4m3fn_to_f32(b: u8) -> f32 {
    let u = u32::from(b);
    let sgn = (u & 0x80) << 24;
    let exp = (u >> 3) & 0xF;
    let man = u & 7;
    if exp == 0 {
        let v = (man as f32) * (1.0f32 / 512.0f32);
        return if (u & 0x80) != 0 { -v } else { v };
    }
    if exp == 15 && man == 7 {
        return 0.0;
    }
    f32::from_bits(sgn | ((exp + 120) << 23) | (man << 20))
}

/// Nearest-value OCP FP8 E4M3FN encoder.
pub fn f32_to_fp8_e4m3fn(x: f32) -> u8 {
    if !x.is_finite() || x == 0.0 {
        return if x.is_sign_negative() && x == 0.0 {
            0x80
        } else {
            0x00
        };
    }
    let neg = x < 0.0;
    let ax = x.abs().min(448.0);
    let mut best_u = 0u8;
    let mut best_err = f32::INFINITY;
    for u in 0u8..=126u8 {
        let val = fp8_e4m3fn_to_f32(u);
        let err = (ax - val).abs();
        if err < best_err {
            best_err = err;
            best_u = u;
        }
    }
    if neg {
        best_u | 0x80
    } else {
        best_u
    }
}

/// Pure-CPU reference decoder for one split-plane `Q4PLES1\0` row -> BF16 `u16`.
#[allow(clippy::too_many_arguments)]
pub fn decode_q4ples1_row_bf16_u16(
    codes: &[u8],
    q_scale: u8,
    head_dim: usize,
    mult: u32,
    mask: u32,
    lo: f32,
    step: f32,
    mu_fp8: &[u8],
    mu_scale: f32,
    flags: u32,
) -> Result<Vec<u16>> {
    let code_bytes = codes.len();
    if mu_fp8.len() != head_dim || code_bytes < 3 || head_dim == 0 {
        return Err(FormatError::Contract(format!(
            "invalid Q4PLES1 decode inputs: code_bytes={code_bytes}, head_dim={head_dim}, mu_fp8={}",
            mu_fp8.len()
        )));
    }
    let code_bits = (code_bytes * 8) as u32;
    let hd_u32 = head_dim as u32;

    let mut q = vec![0.0f64; head_dim];
    let mut norm2 = 0.0f64;
    for (d, q_slot) in q.iter_mut().enumerate() {
        let end_bit = ((d as u32 + 1) * code_bits) / hd_u32;
        let mut sbit = end_bit + code_bits - 15;
        if sbit >= code_bits {
            sbit -= code_bits;
        }
        let bpos = (sbit >> 3) as usize;
        let sh = sbit & 7;
        let bpos1 = if bpos + 1 < code_bytes {
            bpos + 1
        } else {
            bpos + 1 - code_bytes
        };
        let bpos2 = if bpos + 2 < code_bytes {
            bpos + 2
        } else {
            bpos + 2 - code_bytes
        };
        let w24 = (u32::from(codes[bpos]) << 16)
            | (u32::from(codes[bpos1]) << 8)
            | u32::from(codes[bpos2]);
        let cw = (w24 >> (9 - sh)) & 0x7FFF;
        let h_bits = decode_hash_mask_w15(cw as u16, mult, mask);
        let qv = f64::from(f16_to_f32(h_bits));
        *q_slot = qv;
        norm2 += qv * qv;
    }

    let norm = if (flags & Q4PLES1_FLAG_VALIN_UNIT_NORM) != 0 {
        norm2.sqrt().max(1e-12f64)
    } else {
        1.0f64
    };
    let alpha_q = f64::from((lo + step * f32::from(q_scale)).exp());
    let use_mean = (flags & Q4PLES1_FLAG_MEAN_FP8) != 0;
    let ms_f64 = f64::from(mu_scale);

    let mut out = vec![0u16; head_dim];
    for d in 0..head_dim {
        let mu = if use_mean {
            f64::from(fp8_e4m3fn_to_f32(mu_fp8[d])) * ms_f64
        } else {
            0.0f64
        };
        let rec = (mu + alpha_q * (q[d] / norm)) as f32;
        out[d] = f32_to_bf16_u16(rec);
    }
    Ok(out)
}

/// Deterministic Qwen4/Qwen3.8 EOS-aware 16-head PLE n-gram token hasher
/// (bit-identical to `q38c::ple::Ngram::try_rows`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PleTokenHasher {
    /// 3 multiplicative mixing primes (`[m0, m1, m2]`).
    pub mult: [i64; 3],
    /// Per-head hash table modulus (`16` positive entries: 8 bigram + 8 trigram).
    pub sizes: [i64; 16],
    /// Per-head base row offsets (`16` entries).
    pub offsets: [i64; 16],
    /// EOS token ID substituted at sequence boundaries.
    pub eos_id: u32,
    /// Vocabulary upper bound for out-of-range token guards.
    pub vocab_size: usize,
}

impl PleTokenHasher {
    /// Construct and validate a deterministic PLE token hasher.
    pub fn new(
        mult: [i64; 3],
        sizes: [i64; 16],
        offsets: [i64; 16],
        eos_id: u32,
        vocab_size: usize,
    ) -> Result<Self> {
        if vocab_size == 0 {
            return Err(FormatError::Contract("PLE vocab_size must be > 0".into()));
        }
        for (h, &sz) in sizes.iter().enumerate() {
            if sz <= 0 {
                return Err(FormatError::Contract(format!(
                    "PLE head {h} has non-positive table size {sz}"
                )));
            }
        }
        Ok(Self {
            mult,
            sizes,
            offsets,
            eos_id,
            vocab_size,
        })
    }

    /// Compute the 16 hashed PLE table row IDs for token `t0` given preceding tokens `(p1, p2)`.
    pub fn hash_rows(&self, t0: u32, p1: Option<u32>, p2: Option<u32>) -> Result<[i64; 16]> {
        for (label, tok) in [("t0", Some(t0)), ("p1", p1), ("p2", p2)] {
            if let Some(t) = tok {
                if (t as usize) >= self.vocab_size {
                    return Err(FormatError::Contract(format!(
                        "PLE {label} token {t} >= vocab_size {}",
                        self.vocab_size
                    )));
                }
            }
        }
        let e = self.eos_id;
        let s1 = p1.unwrap_or(e);
        let s2 = if s1 == e { e } else { p2.unwrap_or(e) };
        let sh = [i64::from(t0), i64::from(s1), i64::from(s2)];
        let mut r = [0i64; 16];
        for ng in 2..=3usize {
            let st = (ng - 2) * 8;
            let mut m = sh[0].wrapping_mul(self.mult[0]);
            for (&tok, &mul) in sh[1..ng].iter().zip(&self.mult[1..ng]) {
                m ^= tok.wrapping_mul(mul);
            }
            for j in 0..8 {
                r[st + j] = m.rem_euclid(self.sizes[st + j]) + self.offsets[st + j];
            }
        }
        Ok(r)
    }
}
