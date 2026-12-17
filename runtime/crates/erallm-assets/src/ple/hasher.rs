//! Scalar helpers, pure-CPU `Q4PLES1\0` row reference decoder, and 16-head PLE n-gram hasher.

use erallm_format::{FormatError, Result};

use super::{
    validate_runtime_q4ples1_code_bytes, Q4PLES1_FLAG_MEAN_FP8, Q4PLES1_FLAG_VALIN_UNIT_NORM,
    Q4PLES1_MAX_SHARDS, Q4PLES1_MAX_SHARD_BYTES, Q4PLES1_PAGE_ALIGN,
};
use crate::trellis::{decode_hash_mask_w15, f16_to_f32};

/// Fixed PLE n-gram order implemented by [`PleTokenHasher`] (bigrams and trigrams).
pub const PLE_NGRAM_SIZE: usize = 3;
/// Fixed PLE head count per n-gram order (`8` bigram + `8` trigram heads).
pub const PLE_HEADS_PER_NGRAM: usize = 8;
/// Total PLE hash heads (`(PLE_NGRAM_SIZE - 1) * PLE_HEADS_PER_NGRAM = 16`).
pub const PLE_NUM_HEADS: usize = (PLE_NGRAM_SIZE - 1) * PLE_HEADS_PER_NGRAM;

/// Standard IEEE 802.3 CRC32 (matches Python `zlib.crc32(data) & 0xFFFFFFFF`).
#[inline]
pub fn ieee_crc32(data: &[u8]) -> u32 {
    erallm_format::crc32_ieee(data)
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
    validate_runtime_q4ples1_code_bytes(code_bytes)?;
    if mu_fp8.len() != head_dim || head_dim == 0 {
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

/// Typed failure for [`validate_ple_row_intervals_checked`], allowing callers to preserve
/// backend-specific error strings while sharing widened reachable-interval validation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PleRowIntervalError {
    /// `sizes` or `offsets` does not contain [`PLE_NUM_HEADS`] entries.
    HeadCountMismatch {
        /// Length of `sizes`.
        sizes_len: usize,
        /// Length of `offsets`.
        offsets_len: usize,
    },
    /// `total_rows` is zero.
    EmptyTable,
    /// A head has a non-positive modulus `size` or negative `offset`.
    InvalidInterval {
        /// Zero-based head index (`0..16`).
        head: usize,
        /// Per-head modulus (table vocabulary size).
        size: i64,
        /// Per-head base row offset.
        offset: i64,
    },
    /// A head's reachable half-open interval `[offset, offset + size)` exceeds `total_rows`.
    OutOfBounds {
        /// Zero-based head index (`0..16`).
        head: usize,
        /// Per-head base row offset.
        offset: i64,
        /// Exclusive upper row bound (`offset + size` in widened `u128`).
        end: u128,
        /// Available PLE table row count.
        total_rows: usize,
    },
    /// A head's maximum reachable row (`offset + size - 1`) overflows `i64`.
    RowIndexOverflow {
        /// Zero-based head index (`0..16`).
        head: usize,
        /// Per-head modulus (table vocabulary size).
        size: i64,
        /// Per-head base row offset.
        offset: i64,
    },
}

/// Validate that all 16 PLE head reachable intervals `[offset, offset + size)` have positive
/// sizes, non-negative offsets, widened `u128` sums `offset + size <= total_rows`, and
/// representable `i64` row indices.
pub fn validate_ple_row_intervals_checked(
    sizes: &[i64],
    offsets: &[i64],
    total_rows: usize,
) -> std::result::Result<(), PleRowIntervalError> {
    if sizes.len() != PLE_NUM_HEADS || offsets.len() != PLE_NUM_HEADS {
        return Err(PleRowIntervalError::HeadCountMismatch {
            sizes_len: sizes.len(),
            offsets_len: offsets.len(),
        });
    }
    if total_rows == 0 {
        return Err(PleRowIntervalError::EmptyTable);
    }
    let limit = total_rows as u128;
    for head in 0..PLE_NUM_HEADS {
        let size = sizes[head];
        let offset = offsets[head];
        if size <= 0 || offset < 0 {
            return Err(PleRowIntervalError::InvalidInterval { head, size, offset });
        }
        let end = u128::from(offset.unsigned_abs())
            .checked_add(u128::from(size.unsigned_abs()))
            .ok_or(PleRowIntervalError::RowIndexOverflow { head, size, offset })?;
        if end > limit {
            return Err(PleRowIntervalError::OutOfBounds {
                head,
                offset,
                end,
                total_rows,
            });
        }
        if offset.checked_add(size - 1).is_none() {
            return Err(PleRowIntervalError::RowIndexOverflow { head, size, offset });
        }
    }
    Ok(())
}

/// Validate all 16 PLE head reachable intervals against `total_rows`, returning [`FormatError`].
pub fn validate_ple_row_intervals(sizes: &[i64], offsets: &[i64], total_rows: usize) -> Result<()> {
    validate_ple_row_intervals_checked(sizes, offsets, total_rows).map_err(|err| {
        FormatError::Contract(match err {
            PleRowIntervalError::HeadCountMismatch {
                sizes_len,
                offsets_len,
            } => format!(
                "PLE expected {PLE_NUM_HEADS} head sizes/offsets (got {sizes_len}, {offsets_len})"
            ),
            PleRowIntervalError::EmptyTable => "PLE table has 0 rows".into(),
            PleRowIntervalError::InvalidInterval { head, size, offset } => {
                format!("PLE head {head} invalid interval (size={size}, offset={offset})")
            }
            PleRowIntervalError::OutOfBounds {
                head,
                offset,
                end,
                total_rows,
            } => format!(
                "PLE head {head} reachable rows [{offset}..{end}) exceed total_rows={total_rows}"
            ),
            PleRowIntervalError::RowIndexOverflow { head, size, offset } => format!(
                "PLE head {head} reachable row index overflows i64 (size={size}, offset={offset})"
            ),
        })
    })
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
        for head in 0..PLE_NUM_HEADS {
            let size = sizes[head];
            let offset = offsets[head];
            if size <= 0 {
                return Err(FormatError::Contract(format!(
                    "PLE head {head} has non-positive table size {size}"
                )));
            }
            if offset < 0 {
                return Err(FormatError::Contract(format!(
                    "PLE head {head} has negative offset {offset}"
                )));
            }
            if offset.checked_add(size - 1).is_none() {
                return Err(FormatError::Contract(format!(
                    "PLE head {head} row interval overflows i64 (offset={offset}, size={size})"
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

    /// Validate that every head's reachable row interval fits within `0..total_rows`.
    pub fn validate_row_intervals(&self, total_rows: usize) -> Result<()> {
        validate_ple_row_intervals(&self.sizes, &self.offsets, total_rows)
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
        for ng in 2..=PLE_NGRAM_SIZE {
            let st = (ng - 2) * PLE_HEADS_PER_NGRAM;
            let mut m = sh[0].wrapping_mul(self.mult[0]);
            for (&tok, &mul) in sh[1..ng].iter().zip(&self.mult[1..ng]) {
                m ^= tok.wrapping_mul(mul);
            }
            for j in 0..PLE_HEADS_PER_NGRAM {
                let idx = st + j;
                let size = self.sizes[idx];
                let offset = self.offsets[idx];
                if size <= 0 || offset < 0 {
                    return Err(FormatError::Contract(format!(
                        "PLE head {idx} invalid interval (size={size}, offset={offset})"
                    )));
                }
                r[idx] = m.rem_euclid(size).checked_add(offset).ok_or_else(|| {
                    FormatError::Contract(format!(
                        "PLE head {idx} row index overflow (offset={offset}, size={size})"
                    ))
                })?;
            }
        }
        Ok(r)
    }
}

/// Typed planning failure for [`plan_code_shards_checked`], allowing callers to preserve
/// backend-specific legacy error strings without duplicating shard geometry arithmetic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CodeShardPlanError {
    /// `total_rows` exceeds `u32::MAX`.
    RowIndexOverflow {
        /// Requested row count.
        total_rows: usize,
    },
    /// `total_rows * code_bytes` overflows `usize`.
    TotalBytesOverflow,
    /// `code_bytes` is too large to fit one page-aligned shard within [`Q4PLES1_MAX_SHARD_BYTES`].
    CodeBytesTooLarge {
        /// Row width in bytes.
        code_bytes: usize,
    },
    /// Single shard byte extent (`shard_rows * code_bytes`) exceeds `u32::MAX`.
    ShardExtentOverflow {
        /// Planned rows per shard.
        shard_rows: usize,
        /// Row width in bytes.
        code_bytes: usize,
    },
    /// Required shard count exceeds [`Q4PLES1_MAX_SHARDS`].
    TooManyShards {
        /// Planned shard count.
        num_shards: usize,
        /// Requested row count.
        total_rows: usize,
        /// Row width in bytes.
        code_bytes: usize,
    },
}

/// Compute `(shard_rows, num_shards)` for sharding a `codes` plane across `1..=8` `< 3.6 GB`
/// shards, returning a typed [`CodeShardPlanError`] on failure.
pub fn plan_code_shards_checked(
    total_rows: usize,
    code_bytes: usize,
) -> std::result::Result<(usize, usize), CodeShardPlanError> {
    if total_rows > u32::MAX as usize {
        return Err(CodeShardPlanError::RowIndexOverflow { total_rows });
    }
    let total_codes = total_rows
        .checked_mul(code_bytes)
        .ok_or(CodeShardPlanError::TotalBytesOverflow)?;
    let shard_rows = if total_codes <= Q4PLES1_MAX_SHARD_BYTES {
        total_rows.max(1)
    } else {
        let raw = Q4PLES1_MAX_SHARD_BYTES / code_bytes;
        let aligned = (raw / Q4PLES1_PAGE_ALIGN) * Q4PLES1_PAGE_ALIGN;
        if aligned == 0 {
            return Err(CodeShardPlanError::CodeBytesTooLarge { code_bytes });
        }
        aligned
    };
    if (shard_rows as u64).saturating_mul(code_bytes as u64) > u32::MAX as u64 {
        return Err(CodeShardPlanError::ShardExtentOverflow {
            shard_rows,
            code_bytes,
        });
    }
    let num_shards = total_rows.max(1).div_ceil(shard_rows);
    if num_shards > Q4PLES1_MAX_SHARDS {
        return Err(CodeShardPlanError::TooManyShards {
            num_shards,
            total_rows,
            code_bytes,
        });
    }
    Ok((shard_rows, num_shards))
}

#[cfg(test)]
mod tests {
    use super::super::plan_code_shards;
    use super::*;

    #[test]
    fn plan_code_shards_pin_boundaries_and_legacy_errors() {
        assert_eq!(plan_code_shards(0, 64).unwrap(), (1, 1));
        let exact_rows = Q4PLES1_MAX_SHARD_BYTES / 64;
        assert_eq!(plan_code_shards(exact_rows, 64).unwrap(), (exact_rows, 1));
        let (sr_over, ns_over) = plan_code_shards(exact_rows + 1, 64).unwrap();
        assert_eq!(ns_over, 2);
        assert_eq!(sr_over % Q4PLES1_PAGE_ALIGN, 0);

        let (sr_8b, ns_8b) = plan_code_shards(160_003_086, 128).unwrap();
        assert_eq!(ns_8b, 6);
        assert_eq!(plan_code_shards(sr_8b * 8, 128).unwrap(), (sr_8b, 8));
        assert_eq!(
            plan_code_shards(sr_8b * 8 + 1, 128)
                .unwrap_err()
                .to_string(),
            "format contract violation: Q4PLES1 requires 9 shards (> max 8)"
        );
        assert_eq!(
            plan_code_shards(1 << 20, usize::MAX)
                .unwrap_err()
                .to_string(),
            "format contract violation: plan_code_shards: total codes bytes overflow"
        );
        assert_eq!(
            plan_code_shards(2, Q4PLES1_MAX_SHARD_BYTES)
                .unwrap_err()
                .to_string(),
            format!(
                "format contract violation: code_bytes={Q4PLES1_MAX_SHARD_BYTES} too large for page-aligned shard"
            )
        );
        let over_u32 = (u32::MAX as usize) + 1;
        assert_eq!(
            plan_code_shards(over_u32, 3).unwrap_err().to_string(),
            format!(
                "format contract violation: Q4PLES1 total_rows={over_u32} exceeds 32-bit row index limit {}",
                u32::MAX
            )
        );
    }

    #[test]
    fn ple_row_intervals_and_standalone_hasher_checked_bounds() {
        use crate::{DEFAULT_PLE_HEAD_OFFSETS, DEFAULT_PLE_HEAD_SIZES};

        assert_eq!(
            validate_ple_row_intervals_checked(&[1; 15], &[0; 16], 16),
            Err(PleRowIntervalError::HeadCountMismatch {
                sizes_len: 15,
                offsets_len: 16
            })
        );
        assert_eq!(
            validate_ple_row_intervals_checked(&[1; 16], &[0; 16], 0),
            Err(PleRowIntervalError::EmptyTable)
        );

        let sizes = [1i64; 16];
        let mut offs: [i64; 16] = std::array::from_fn(|i| i as i64);
        assert_eq!(
            validate_ple_row_intervals_checked(&sizes, &offs, 16),
            Ok(())
        );
        assert!(validate_ple_row_intervals(&[16; 16], &[0; 16], 16).is_ok());

        // offset + size == total_rows + 1 fails.
        assert!(matches!(
            validate_ple_row_intervals_checked(&[17; 16], &[0; 16], 16),
            Err(PleRowIntervalError::OutOfBounds {
                head: 0,
                offset: 0,
                end: 17,
                total_rows: 16
            })
        ));
        // offset == total_rows with size 1 fails.
        offs[15] = 16;
        assert!(matches!(
            validate_ple_row_intervals_checked(&sizes, &offs, 16),
            Err(PleRowIntervalError::OutOfBounds {
                head: 15,
                offset: 16,
                end: 17,
                total_rows: 16
            })
        ));
        // Negative offset and non-positive size fail.
        offs[15] = -1;
        assert!(matches!(
            validate_ple_row_intervals_checked(&sizes, &offs, 16),
            Err(PleRowIntervalError::InvalidInterval {
                head: 15,
                size: 1,
                offset: -1
            })
        ));
        offs[15] = i64::MIN;
        assert!(matches!(
            validate_ple_row_intervals_checked(&sizes, &offs, 16),
            Err(PleRowIntervalError::InvalidInterval { head: 15, .. })
        ));
        assert!(matches!(
            validate_ple_row_intervals_checked(&[0; 16], &[0; 16], 16),
            Err(PleRowIntervalError::InvalidInterval {
                head: 0,
                size: 0,
                ..
            })
        ));

        // Widened overflow protection: small table -> OutOfBounds; huge table -> RowIndexOverflow.
        offs = [0; 16];
        offs[2] = i64::MAX;
        assert!(matches!(
            validate_ple_row_intervals_checked(&[2; 16], &offs, 16),
            Err(PleRowIntervalError::OutOfBounds { head: 2, .. })
        ));
        assert!(matches!(
            validate_ple_row_intervals_checked(&[i64::MAX; 16], &offs, usize::MAX),
            Err(PleRowIntervalError::RowIndexOverflow { head: 2, .. })
        ));
        #[cfg(target_pointer_width = "64")]
        {
            let exact_i64_end = (i64::MAX as usize) + 1;
            assert!(validate_ple_row_intervals_checked(&[1; 16], &offs, exact_i64_end).is_ok());
            assert!(matches!(
                validate_ple_row_intervals_checked(&[1; 16], &offs, i64::MAX as usize),
                Err(PleRowIntervalError::OutOfBounds { head: 2, .. })
            ));
        }

        // Default Qwen4 tables span exactly 160_003_086 rows.
        assert!(validate_ple_row_intervals(
            &DEFAULT_PLE_HEAD_SIZES,
            &DEFAULT_PLE_HEAD_OFFSETS,
            160_003_086
        )
        .is_ok());
        assert!(validate_ple_row_intervals(
            &DEFAULT_PLE_HEAD_SIZES,
            &DEFAULT_PLE_HEAD_OFFSETS,
            160_003_085
        )
        .is_err());
        assert!(
            validate_ple_row_intervals(&DEFAULT_PLE_HEAD_SIZES, &DEFAULT_PLE_HEAD_OFFSETS, 16)
                .is_err()
        );

        // Standalone PleTokenHasher constructor and struct-literal hash_rows checked addition.
        assert!(PleTokenHasher::new([31, 131, 1313], [4; 16], [-1; 16], 0, 16).is_err());
        assert!(PleTokenHasher::new([31, 131, 1313], [2; 16], [i64::MAX; 16], 0, 16).is_err());
        let ok_h = PleTokenHasher::new([31, 131, 1313], [4; 16], [12; 16], 0, 16).unwrap();
        assert!(ok_h.validate_row_intervals(16).is_ok());
        assert!(ok_h.validate_row_intervals(15).is_err());
        let raw_overflow = PleTokenHasher {
            mult: [31, 131, 1313],
            sizes: [10; 16],
            offsets: [i64::MAX; 16],
            eos_id: 0,
            vocab_size: 16,
        };
        assert!(raw_overflow.hash_rows(3, Some(5), Some(7)).is_err());
        let raw_neg = PleTokenHasher {
            offsets: [-5; 16],
            ..raw_overflow
        };
        assert!(raw_neg.hash_rows(3, Some(5), Some(7)).is_err());
    }

    #[test]
    #[allow(unsafe_code)] // test-owned scratch files stay unmodified while mapped
    fn runtime_q4ples1_code_bytes_gate_3_to_4096() {
        use std::path::{Path, PathBuf};

        use super::super::{
            Q4Ples1Header, Q4Ples1Table, Q4PLES1_FLAG_MEAN_FP8, Q4PLES1_FLAG_UNIFORM_F,
            Q4PLES1_FLAG_VALIN_UNIT_NORM, Q4PLES1_RUNTIME_MAX_CODE_BYTES,
            Q4PLES1_RUNTIME_MIN_CODE_BYTES, Q4PLES1_SCALE_BITS, Q4PLES1_VERSION, Q4PLES1_WINDOW_L,
        };
        use crate::trellis::{TRELLIS_W15, TRELLIS_W15_DIGEST_U32};
        use crate::PleHostEngine;

        assert_eq!(Q4PLES1_RUNTIME_MIN_CODE_BYTES, 3);
        assert_eq!(Q4PLES1_RUNTIME_MAX_CODE_BYTES, 4096);
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/ref_audit")
            .join(format!("ple_cb_gate_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let head_dim = 128usize;
        let mu = vec![0u8; head_dim];
        let (mult, mask) = TRELLIS_W15[0];
        let flags = Q4PLES1_FLAG_MEAN_FP8 | Q4PLES1_FLAG_VALIN_UNIT_NORM | Q4PLES1_FLAG_UNIFORM_F;

        for (cb, expect_ok) in [(2usize, false), (3, true), (4096, true), (4097, false)] {
            assert_eq!(validate_runtime_q4ples1_code_bytes(cb).is_ok(), expect_ok);
            let codes = vec![0x5Au8; cb];
            assert_eq!(
                decode_q4ples1_row_bf16_u16(
                    &codes, 64, head_dim, mult, mask, -3.0, 0.02, &mu, 0.01, flags
                )
                .is_ok(),
                expect_ok,
                "decode_q4ples1_row_bf16_u16 cb={cb}"
            );
            let p = dir.join(format!("ple_cb_{cb}.bin"));
            let codes_off = Q4Ples1Header::codes_base_offset(head_dim);
            let hdr = Q4Ples1Header {
                path: p.clone(),
                version: Q4PLES1_VERSION,
                num_heads: 16,
                head_dim,
                window_l: Q4PLES1_WINDOW_L,
                code_bits: cb * 8,
                code_bytes: cb,
                scale_bits: Q4PLES1_SCALE_BITS,
                flags,
                total_rows: 1,
                codes_offset: codes_off,
                scales_offset: codes_off + cb,
                trellis_digest: TRELLIS_W15_DIGEST_U32,
                weight_scale: 1.0,
                meta_crc32: 0,
                head_mult_mask: [(mult, mask); 16],
                head_mean_fp8: vec![0u8; 16 * head_dim],
                head_mean_scale: [0.01; 16],
                head_scale_lo_step: [(-3.0, 0.02); 16],
            };
            let blob = hdr.serialize_split_planes(&codes, &[64]).unwrap();
            assert_eq!(
                Q4Ples1Header::parse_bytes(PathBuf::from("mem.bin"), &blob, blob.len() as u64)
                    .is_ok(),
                expect_ok,
                "Q4Ples1Header::parse_bytes cb={cb}"
            );
            std::fs::write(&p, &blob).unwrap();
            // SAFETY: test-owned scratch file stays unmodified while mapped.
            assert_eq!(
                unsafe { PleHostEngine::open(&p) }.is_ok(),
                expect_ok,
                "PleHostEngine::open cb={cb}"
            );
        }

        // Directly verify PleHostEngine::from_table enforces the shared gate on mutated headers.
        let ok_path = dir.join("ple_cb_3.bin");
        for bad_cb in [2usize, 4097] {
            // SAFETY: test-owned scratch file stays unmodified while mapped.
            let mut tbl = unsafe { Q4Ples1Table::open_lazy(&ok_path) }.unwrap();
            tbl.header.code_bytes = bad_cb;
            tbl.header.code_bits = bad_cb * 8;
            assert!(
                PleHostEngine::from_table(tbl).is_err(),
                "from_table cb={bad_cb}"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
