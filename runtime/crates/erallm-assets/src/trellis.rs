//! Canonical `trellis-w15` trellis quantization codebook, digest verifier, and tensor descriptors.

use erallm_format::{FormatError, Result};
use serde_json::Value;

/// TRELLIS sliding window width in bits (`w15`, `0x7FFF` mask; `w16` is forbidden).
pub const WINDOW: u32 = 15;
/// Bitmask for a 15-bit TRELLIS codeword window.
pub const WINDOW_MASK: u32 = (1u32 << WINDOW) - 1;
/// Lowest even trellis rate `n` in [`TRELLIS_W15`].
pub const TRELLIS_W15_N_LO: usize = 16;
/// Highest even trellis rate `n` in [`TRELLIS_W15`].
pub const TRELLIS_W15_N_HI: usize = 128;
/// Pinned 8-hex SHA-256 digest prefix of [`TRELLIS_W15`].
pub const TRELLIS_W15_DIGEST: &str = "37f72431";
/// Numeric form of [`TRELLIS_W15_DIGEST`] embedded in `Q4PLES1\0` headers.
pub const TRELLIS_W15_DIGEST_U32: u32 = 0x37f7_2431;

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
        Ok(Self {
            name: name.into(),
            k,
            n,
            rate_n,
            in_tiles,
            out_tiles,
            trellis_bytes: (in_tiles * out_tiles * rate_n * 2) as u64,
            suh_bytes: (k * 2) as u64,
            svh_bytes: (n * 2) as u64,
        })
    }

    /// Nominal bits-per-weight including `suh` and `svh` metadata.
    pub fn effective_bpw(&self) -> f64 {
        let total_bits = ((self.trellis_bytes + self.suh_bytes + self.svh_bytes) * 8) as f64;
        total_bits / ((self.k * self.n) as f64)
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

const SHA256_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity((data.len() + 9 + 63) & !63);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0u32; 64];
    for chunk in padded.as_chunks::<64>().0 {
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[4 * i],
                chunk[4 * i + 1],
                chunk[4 * i + 2],
                chunk[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (hv, dv) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *hv = hv.wrapping_add(dv);
        }
    }
    let mut out = [0u8; 32];
    for (i, hv) in h.iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&hv.to_be_bytes());
    }
    out
}

/// First 8 lowercase hex digits of SHA-256 over `<n>,<mult:08x>,<mask:08x>\n`.
pub fn codebook_digest(rows: &[(u32, u32)], n_lo: usize) -> String {
    use std::fmt::Write;
    let mut buf = String::with_capacity(rows.len() * 24);
    for (i, &(mult, mask)) in rows.iter().enumerate() {
        let n = n_lo + 2 * i;
        let _ = writeln!(&mut buf, "{n},{mult:08x},{mask:08x}");
    }
    let hash = sha256(buf.as_bytes());
    format!(
        "{:02x}{:02x}{:02x}{:02x}",
        hash[0], hash[1], hash[2], hash[3]
    )
}

/// Verify a `trellis-w15` `(mult, mask)` table against an expected 8-hex digest.
pub fn verify_trellis_w15_table(rows: &[(u32, u32)], expected: &str) -> Result<String> {
    if rows.len() != 57 {
        return Err(FormatError::Contract(format!(
            "trellis-w15 table length {} != 57",
            rows.len()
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
    if !(TRELLIS_W15_N_LO..=TRELLIS_W15_N_HI).contains(&rate_n) || !rate_n.is_multiple_of(2) {
        return None;
    }
    Some(TRELLIS_W15[(rate_n - TRELLIS_W15_N_LO) / 2])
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
