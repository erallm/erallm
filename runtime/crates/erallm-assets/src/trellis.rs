//! Canonical `trellis-w15` trellis quantization codebook, digest verifier, and tensor descriptors.

use erallm_format::{FormatError, Result};
use serde_json::Value;

/// TRELLIS sliding window width in bits (`w15`, `0x7FFF` mask; `w16` is forbidden).
pub const WINDOW: u32 = erallm_format::WINDOW_BITS;
/// Bitmask for a 15-bit TRELLIS codeword window.
pub const WINDOW_MASK: u32 = erallm_format::WINDOW_MASK;
/// Lowest even trellis rate `n` in [`TRELLIS_W15`].
pub const TRELLIS_W15_N_LO: usize = erallm_format::RATE_N_LO;
/// Highest even trellis rate `n` in [`TRELLIS_W15`].
pub const TRELLIS_W15_N_HI: usize = erallm_format::RATE_N_HI;
/// Pinned 8-hex SHA-256 digest prefix of [`TRELLIS_W15`].
pub const TRELLIS_W15_DIGEST: &str = erallm_format::CODEBOOK_DIGEST_PREFIX;
/// Numeric form of [`TRELLIS_W15_DIGEST`] embedded in `Q4PLES1\0` headers.
pub const TRELLIS_W15_DIGEST_U32: u32 = erallm_format::CODEBOOK_DIGEST_U32;

/// Exact 57-row `(mult, mask)` codebook table for `trellis-w15`, even `n = 16..=128` (`K1..K8`).
pub const TRELLIS_W15: [(u32, u32); 57] = erallm_format::TRELLIS_W15_TABLE;

/// Tensor-core 16x16 tile permutation (`TENSOR_CORE_PERM[seq_idx] = r * 16 + c`).
pub const TENSOR_CORE_PERM: [u8; 256] = build_tensor_core_perm();

const fn build_tensor_core_perm() -> [u8; 256] {
    let mut out = [0u8; 256];
    let mut th = 0usize;
    while th < 32 {
        let r0 = (th % 4) * 2;
        let c0 = th / 4;
        let b = th * 8;
        let coords = [
            (r0, c0),
            (r0 + 1, c0),
            (r0 + 8, c0),
            (r0 + 9, c0),
            (r0, c0 + 8),
            (r0 + 1, c0 + 8),
            (r0 + 8, c0 + 8),
            (r0 + 9, c0 + 8),
        ];
        let mut j = 0usize;
        while j < 8 {
            out[b + j] = (coords[j].0 * 16 + coords[j].1) as u8;
            j += 1;
        }
        th += 1;
    }
    out
}

/// Pure-CPU descriptor for a dense `trellis-w15` matrix (`trellis`, `suh`, `svh`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StqTensorDescriptor {
    /// Logical tensor base name.
    pub name: String,
    /// Input dimension (`in_tiles * 16`).
    pub k: usize,
    /// Output dimension (`out_tiles * 16`).
    pub n: usize,
    /// Even trellis rate `n` in `16..=128`.
    pub rate_n: usize,
    /// Input 16-element tile count.
    pub in_tiles: usize,
    /// Output 16-element tile count.
    pub out_tiles: usize,
    /// Expected payload byte length of `.trellis` (`U16`).
    pub trellis_bytes: u64,
    /// Expected payload byte length of `.suh` (`F16`).
    pub suh_bytes: u64,
    /// Expected payload byte length of `.svh` (`F16`).
    pub svh_bytes: u64,
}

impl StqTensorDescriptor {
    /// Build and validate a dense STQ descriptor from dimensions and rate `rate_n`.
    pub fn new(name: impl Into<String>, k: usize, n: usize, rate_n: usize) -> Result<Self> {
        if k == 0 || n == 0 || !k.is_multiple_of(128) || !n.is_multiple_of(128) {
            return Err(FormatError::Contract(format!(
                "STQ tensor dimensions k={k}, n={n} must be positive multiples of 128"
            )));
        }
        if trellis_w15_pair(rate_n).is_none() {
            return Err(FormatError::Contract(format!(
                "invalid trellis-w15 rate_n={rate_n} (expected even in {TRELLIS_W15_N_LO}..={TRELLIS_W15_N_HI})"
            )));
        }
        let in_tiles = k / 16;
        let out_tiles = n / 16;
        let trellis_bytes = u64::try_from(in_tiles)
            .ok()
            .and_then(|a| a.checked_mul(u64::try_from(out_tiles).ok()?))
            .and_then(|a| a.checked_mul(u64::try_from(rate_n).ok()?))
            .and_then(|a| a.checked_mul(2))
            .ok_or_else(|| {
                FormatError::Contract(format!(
                    "STQ tensor byte length overflow for k={k}, n={n}, rate_n={rate_n}"
                ))
            })?;
        let suh_bytes = u64::try_from(k)
            .ok()
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| FormatError::Contract(format!("STQ suh_bytes overflow for k={k}")))?;
        let svh_bytes = u64::try_from(n)
            .ok()
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| FormatError::Contract(format!("STQ svh_bytes overflow for n={n}")))?;
        Ok(Self {
            name: name.into(),
            k,
            n,
            rate_n,
            in_tiles,
            out_tiles,
            trellis_bytes,
            suh_bytes,
            svh_bytes,
        })
    }

    /// Nominal bits-per-weight including `suh` and `svh` metadata.
    pub fn effective_bpw(&self) -> f64 {
        let total_bits =
            ((self.trellis_bytes as f64) + (self.suh_bytes as f64) + (self.svh_bytes as f64)) * 8.0;
        total_bits / ((self.k as f64) * (self.n as f64))
    }
}

/// Per-expert metadata entry for ragged `trellis-w15` MoE execution.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StqExpertMeta {
    /// Trellis rate `n` for this expert.
    pub rate_n: u16,
    /// Ragged group index.
    pub group_idx: u16,
    /// Expert index inside its ragged group.
    pub local_e: u16,
    /// Explicit struct alignment padding.
    pub _pad: u16,
    /// `u16` element offset into the layer trellis pool.
    pub trellis_u16_off: u64,
    /// `u16` element offset into the layer `suh` pool.
    pub suh_off: u64,
    /// `u16` element offset into the layer `svh` pool.
    pub svh_off: u64,
}

/// First 8 lowercase hex digits of SHA-256 over `<n>,<mult:08x>,<mask:08x>\n`.
pub fn codebook_digest(rows: &[(u32, u32)], n_lo: usize) -> String {
    let full = erallm_format::compute_trellis_w15_digest(rows, n_lo);
    full[..8].to_string()
}

/// Verify a `trellis-w15` `(mult, mask)` table against an expected 8-hex digest.
pub fn verify_trellis_w15_table(rows: &[(u32, u32)], expected: &str) -> Result<String> {
    if rows.len() != TRELLIS_W15.len() {
        return Err(FormatError::Contract(format!(
            "trellis-w15 table length {} != {}",
            rows.len(),
            TRELLIS_W15.len()
        )));
    }
    let got = codebook_digest(rows, TRELLIS_W15_N_LO);
    if got != expected {
        return Err(FormatError::Contract(format!(
            "trellis-w15 codebook digest mismatch: got {got}, expected {expected}"
        )));
    }
    Ok(got)
}

/// Lookup `(mult, mask)` for even rate `rate_n in 16..=128`.
pub fn trellis_w15_pair(rate_n: usize) -> Option<(u32, u32)> {
    erallm_format::trellis_w15_pair(rate_n)
}

/// Validate an `expert_quant` / `trunk_quant` quantization block requires `trellis-w15` (`"37f72431"`).
pub fn verify_config_codebook(block: &Value) -> Result<()> {
    verify_trellis_w15_table(&TRELLIS_W15, TRELLIS_W15_DIGEST)?;
    let fmt = block.get("format").and_then(Value::as_str).unwrap_or("");
    if fmt != "stq" {
        return Err(FormatError::Contract(format!(
            "unsupported STQ format: {fmt:?}"
        )));
    }
    let cb = block.get("codebook").and_then(Value::as_str).unwrap_or("");
    if cb != "trellis" {
        return Err(FormatError::Contract(format!(
            "unsupported STQ codebook: {cb:?} (expected \"trellis\")"
        )));
    }
    let win = block.get("window").and_then(Value::as_u64).unwrap_or(0);
    if win != WINDOW as u64 {
        return Err(FormatError::Contract(format!(
            "unsupported STQ window: {win} (expected {WINDOW}; TRELLIS-w16 forbidden)"
        )));
    }
    let table = block
        .get("codebook_table")
        .and_then(Value::as_str)
        .unwrap_or("");
    if table != "trellis-w15" {
        return Err(FormatError::Contract(format!(
            "unsupported STQ codebook_table: {table:?} (expected \"trellis-w15\")"
        )));
    }
    let digest = block
        .get("codebook_digest")
        .and_then(Value::as_str)
        .unwrap_or("");
    if digest != TRELLIS_W15_DIGEST {
        return Err(FormatError::Contract(format!(
            "STQ codebook_digest mismatch: got {digest:?}, expected {TRELLIS_W15_DIGEST:?}"
        )));
    }
    Ok(())
}

/// Exact IEEE-754 binary16 -> binary32 conversion.
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let frac = (h & 0x03FF) as u32;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let shift = frac.leading_zeros() - 21;
        let e32 = (127 - 14 - shift) << 23;
        let m32 = ((frac << shift) & 0x03FF) << 13;
        f32::from_bits(sign | e32 | m32)
    } else if exp == 31 {
        if frac == 0 {
            f32::from_bits(sign | 0x7F80_0000)
        } else {
            f32::from_bits(sign | 0x7FC0_0000 | (frac << 13))
        }
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13))
    }
}

/// Exact IEEE-754 binary32 -> binary16 conversion (round-to-nearest-even).
#[inline]
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;
    if exp == 255 {
        return if frac == 0 {
            sign | 0x7C00
        } else {
            sign | 0x7E00 | ((frac >> 13) as u16)
        };
    }
    let e = exp - 112;
    if e >= 31 {
        return sign | 0x7C00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = frac | 0x0080_0000;
        let sh = (14 - e) as u32;
        let half = 1u32 << (sh - 1);
        let rem = m & ((1u32 << sh) - 1);
        let q = m >> sh;
        let round = u32::from(rem > half || (rem == half && (q & 1) != 0));
        return sign | ((q + round) as u16);
    }
    let rem = frac & 0x1FFF;
    let q = frac >> 13;
    let round = u32::from(rem > 0x1000 || (rem == 0x1000 && (q & 1) != 0));
    let out = ((e as u32) << 10) + q + round;
    if out >= 0x7C00 {
        sign | 0x7C00
    } else {
        sign | (out as u16)
    }
}

/// Exact BF16 -> `f32`.
#[inline]
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Decode one 15-bit `trellis-w15` codeword window -> IEEE-754 binary16 bits.
#[inline]
pub fn decode_hash_mask_w15(cw: u16, mult: u32, mask: u32) -> u16 {
    let cw_masked = (cw as u32) & WINDOW_MASK;
    let p = cw_masked.wrapping_mul(mult) & mask;
    let sum = f32_to_f16(f16_to_f32((p & 0xFFFF) as u16) + f16_to_f32((p >> 16) as u16));
    f32_to_f16(f16_to_f32(sum) * 4096.0f32)
}
