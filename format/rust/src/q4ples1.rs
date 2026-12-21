//! `Q4PLES1` auxiliary container descriptor and fail-closed binary verifier.

use std::fs::File;
use std::io::Read;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::digest::{crc32_ieee, hex_encode, is_valid_sha256_hex, sha256_file};
use crate::{
    verify_builtin_trellis_w15, FormatError, Result, CODEBOOK_DIGEST_PREFIX, CODEBOOK_DIGEST_U32,
    CODEC_TRELLIS_W15, TRELLIS_W15_TABLE, WINDOW_BITS,
};

/// Canonical container identifier for `Q4PLES1` PLE tables.
pub const CONTAINER_Q4PLES1: &str = "Q4PLES1";
/// 8-byte ASCII magic header required at offset 0 of every `Q4PLES1` binary.
pub const Q4PLES1_MAGIC: &[u8; 8] = b"Q4PLES1\0";
/// Supported `Q4PLES1` container version.
pub const Q4PLES1_VERSION: u16 = 1;
/// Fixed byte size of a `Q4PLES1` binary header (`<8sHHHHHHHHQQQIIII`).
pub const Q4PLES1_HEADER_BYTES: usize = 64;
/// Canonical number of PLE embedding heads in `Q4PLES1`.
pub const Q4PLES1_N_HEADS: u16 = 16;
/// Canonical dimensionality per PLE head in `Q4PLES1`.
pub const Q4PLES1_HEAD_DIM: u16 = 128;
/// Canonical log-uniform scale bitwidth per PLE row in `Q4PLES1`.
pub const Q4PLES1_SCALE_BITS: u16 = 8;

/// Descriptor for an auxiliary binary container (such as a `Q4PLES1` PLE table) in a **Manifest**.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[non_exhaustive]
pub struct AuxContainerSpec {
    /// Container format identifier (currently [`CONTAINER_Q4PLES1`]).
    pub container: String,
    /// Container format version (`1` for `Q4PLES1`).
    pub version: u32,
    /// Safe relative path to the container file inside the **Checkpoint** directory.
    pub file: String,
    /// Canonical **Codec** identifier used for container payloads (`"trellis-w15"`).
    pub codec: String,
    /// Full 64-hex SHA-256 digest of the pinned **Codebook**.
    pub codebook_digest: String,
    /// Packed trellis code bits per row (positive multiple of 8).
    pub code_bits: u16,
    /// Scale bits per row (`8` for `Q4PLES1`).
    pub scale_bits: u16,
    /// Total rows stored in the container.
    pub total_rows: u64,
    /// Number of PLE heads (`16` for `Q4PLES1`).
    pub n_heads: u16,
    /// Dimensionality per PLE head (`128` for `Q4PLES1`).
    pub head_dim: u16,
    /// Optional 64-hex SHA-256 digest of the full container binary.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
}

/// Parsed 64-byte binary header of a `Q4PLES1` container file.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct Q4Ples1Header {
    /// Container format version (`1`).
    pub version: u16,
    /// Number of PLE heads (`16`).
    pub n_heads: u16,
    /// Dimensionality per PLE head (`128`).
    pub head_dim: u16,
    /// Trellis window bits (`15`).
    pub window_l: u16,
    /// Packed code bits per row.
    pub code_bits: u16,
    /// Packed code bytes per row (`code_bits / 8`).
    pub code_bytes: u16,
    /// Log-uniform scale bits per row (`8`).
    pub scale_bits: u16,
    /// Container feature bitflags.
    pub flags: u16,
    /// Total number of rows in the container.
    pub total_rows: u64,
    /// Byte offset of the packed code plane (`64 + shared_meta_bytes`).
    pub codes_offset: u64,
    /// Byte offset of the scale plane (`codes_offset + total_rows * code_bytes`).
    pub scales_offset: u64,
    /// 32-bit `trellis-w15` codebook digest prefix (`0x37f72431`).
    pub digest_u32: u32,
    /// IEEE CRC32 over the shared metadata region `[64..codes_offset]`.
    pub meta_crc32: u32,
}

fn read_u16_le(raw: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([raw[off], raw[off + 1]])
}

fn read_u32_le(raw: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]])
}

fn read_u64_le(raw: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        raw[off],
        raw[off + 1],
        raw[off + 2],
        raw[off + 3],
        raw[off + 4],
        raw[off + 5],
        raw[off + 6],
        raw[off + 7],
    ])
}

/// Parse the 64-byte header of a `Q4PLES1` container and verify its magic, version, reserved words, and `code_bits`.
pub fn parse_q4ples1_header(raw: &[u8]) -> Result<Q4Ples1Header> {
    if raw.len() < Q4PLES1_HEADER_BYTES {
        return Err(FormatError::Contract(format!(
            "truncated Q4PLES1 header: {} < {Q4PLES1_HEADER_BYTES} bytes",
            raw.len()
        )));
    }
    if &raw[0..8] != Q4PLES1_MAGIC {
        return Err(FormatError::Contract(format!(
            "invalid Q4PLES1 magic: expected {:?}, got {:?}",
            Q4PLES1_MAGIC,
            &raw[0..8]
        )));
    }
    let reserved1 = read_u32_le(raw, 52);
    let reserved2 = read_u32_le(raw, 60);
    if reserved1 != 0 || reserved2 != 0 {
        return Err(FormatError::Contract(format!(
            "Q4PLES1 reserved header words must be 0, got reserved1=0x{reserved1:08x} reserved2=0x{reserved2:08x}"
        )));
    }
    let version = read_u16_le(raw, 8);
    if version != Q4PLES1_VERSION {
        return Err(FormatError::Contract(format!(
            "Q4PLES1 header version {version} != {Q4PLES1_VERSION}"
        )));
    }
    let code_bits = read_u16_le(raw, 16);
    if code_bits == 0 || !code_bits.is_multiple_of(8) {
        return Err(FormatError::Contract(format!(
            "Q4PLES1 header code_bits {code_bits} must be a positive multiple of 8"
        )));
    }
    Ok(Q4Ples1Header {
        version,
        n_heads: read_u16_le(raw, 10),
        head_dim: read_u16_le(raw, 12),
        window_l: read_u16_le(raw, 14),
        code_bits,
        code_bytes: read_u16_le(raw, 18),
        scale_bits: read_u16_le(raw, 20),
        flags: read_u16_le(raw, 22),
        total_rows: read_u64_le(raw, 24),
        codes_offset: read_u64_le(raw, 32),
        scales_offset: read_u64_le(raw, 40),
        digest_u32: read_u32_le(raw, 48),
        meta_crc32: read_u32_le(raw, 56),
    })
}

fn validate_q4ples1_spec(expected: &AuxContainerSpec) -> Result<()> {
    if expected.container != CONTAINER_Q4PLES1 {
        return Err(FormatError::Contract(format!(
            "unsupported aux container `{}` (expected `{CONTAINER_Q4PLES1}`)",
            expected.container
        )));
    }
    if expected.codec != CODEC_TRELLIS_W15 {
        return Err(FormatError::Contract(format!(
            "unsupported Q4PLES1 codec `{}` (expected `{CODEC_TRELLIS_W15}`)",
            expected.codec
        )));
    }
    let builtin = verify_builtin_trellis_w15()?;
    if expected.codebook_digest != builtin {
        return Err(FormatError::Contract(format!(
            "Q4PLES1 codebook_digest mismatch: got {}, expected {builtin}",
            expected.codebook_digest
        )));
    }
    if expected.version != u32::from(Q4PLES1_VERSION) {
        return Err(FormatError::Contract(format!(
            "unsupported Q4PLES1 version {} (expected {Q4PLES1_VERSION})",
            expected.version
        )));
    }
    if expected.n_heads != Q4PLES1_N_HEADS || expected.head_dim != Q4PLES1_HEAD_DIM {
        return Err(FormatError::Contract(format!(
            "Q4PLES1 geometry n_heads={} head_dim={} must be {Q4PLES1_N_HEADS}x{Q4PLES1_HEAD_DIM}",
            expected.n_heads, expected.head_dim
        )));
    }
    if expected.scale_bits != Q4PLES1_SCALE_BITS {
        return Err(FormatError::Contract(format!(
            "Q4PLES1 scale_bits {} must equal {Q4PLES1_SCALE_BITS}",
            expected.scale_bits
        )));
    }
    if expected.code_bits == 0 || !expected.code_bits.is_multiple_of(8) {
        return Err(FormatError::Contract(format!(
            "Q4PLES1 code_bits {} must be a positive multiple of 8",
            expected.code_bits
        )));
    }
    if expected.total_rows == 0 {
        return Err(FormatError::Contract(
            "Q4PLES1 total_rows must be positive".to_string(),
        ));
    }
    if let Some(sha) = &expected.sha256 {
        if !is_valid_sha256_hex(sha) {
            return Err(FormatError::Contract(format!(
                "Q4PLES1 sha256 `{sha}` must be 64 lowercase hex characters"
            )));
        }
    }
    Ok(())
}

fn validate_q4ples1_metadata(meta: &[u8], n_heads: usize, head_dim: usize) -> Result<()> {
    let pairs_len = n_heads * 8;
    let mu_fp8_len = n_heads * head_dim;
    let mu_scale_off = pairs_len + mu_fp8_len;
    let lo_step_off = mu_scale_off + n_heads * 4;

    for h in 0..n_heads {
        let p_off = h * 8;
        let mult = read_u32_le(meta, p_off);
        let mask = read_u32_le(meta, p_off + 4);
        if !TRELLIS_W15_TABLE.contains(&(mult, mask)) {
            return Err(FormatError::Contract(format!(
                "Q4PLES1 head {h} codebook pair (0x{mult:08x}, 0x{mask:08x}) is not in trellis-w15"
            )));
        }

        let mu_scale = f32::from_bits(read_u32_le(meta, mu_scale_off + h * 4));
        if !mu_scale.is_finite() || mu_scale < 0.0 {
            return Err(FormatError::Contract(format!(
                "Q4PLES1 head {h} mu_scale invalid ({mu_scale})"
            )));
        }

        let lo = f32::from_bits(read_u32_le(meta, lo_step_off + h * 8));
        let step = f32::from_bits(read_u32_le(meta, lo_step_off + h * 8 + 4));
        if !lo.is_finite() || !step.is_finite() || step <= 0.0 {
            return Err(FormatError::Contract(format!(
                "Q4PLES1 head {h} scale parameters invalid (lo={lo}, step={step})"
            )));
        }
    }
    Ok(())
}

fn check_header_invariants(
    hdr: &Q4Ples1Header,
    expected: &AuxContainerSpec,
    file_len: u64,
) -> Result<usize> {
    if hdr.version != Q4PLES1_VERSION {
        return Err(FormatError::Contract(format!(
            "Q4PLES1 header version {} != {Q4PLES1_VERSION}",
            hdr.version
        )));
    }
    if hdr.n_heads != expected.n_heads || hdr.head_dim != expected.head_dim {
        return Err(FormatError::Contract(format!(
            "Q4PLES1 header geometry {}x{} != manifest {}x{}",
            hdr.n_heads, hdr.head_dim, expected.n_heads, expected.head_dim
        )));
    }
    if hdr.window_l != WINDOW_BITS as u16 {
        return Err(FormatError::Contract(format!(
            "Q4PLES1 header window_l {} != {WINDOW_BITS}",
            hdr.window_l
        )));
    }
    if hdr.code_bits != expected.code_bits || hdr.code_bytes != expected.code_bits / 8 {
        return Err(FormatError::Contract(format!(
            "Q4PLES1 header code_bits/code_bytes ({}/{}) mismatch with manifest code_bits={}",
            hdr.code_bits, hdr.code_bytes, expected.code_bits
        )));
    }
    if hdr.scale_bits != expected.scale_bits {
        return Err(FormatError::Contract(format!(
            "Q4PLES1 header scale_bits {} != manifest {}",
            hdr.scale_bits, expected.scale_bits
        )));
    }
    if hdr.total_rows != expected.total_rows {
        return Err(FormatError::Contract(format!(
            "Q4PLES1 header total_rows {} != manifest {}",
            hdr.total_rows, expected.total_rows
        )));
    }
    if hdr.digest_u32 != CODEBOOK_DIGEST_U32 {
        return Err(FormatError::Contract(format!(
            "Q4PLES1 header digest 0x{:08x} != 0x{CODEBOOK_DIGEST_U32:08x} ({CODEBOOK_DIGEST_PREFIX})",
            hdr.digest_u32
        )));
    }

    let shared_meta_bytes = u64::from(hdr.n_heads) * (8 + u64::from(hdr.head_dim) + 4 + 8);
    let expect_codes_off = (Q4PLES1_HEADER_BYTES as u64) + shared_meta_bytes;
    let codes_plane_bytes = hdr
        .total_rows
        .checked_mul(u64::from(hdr.code_bytes))
        .ok_or_else(|| FormatError::Contract("Q4PLES1 codes byte size overflow".to_string()))?;
    let expect_scales_off = expect_codes_off
        .checked_add(codes_plane_bytes)
        .ok_or_else(|| FormatError::Contract("Q4PLES1 scales_offset overflow".to_string()))?;
    let expect_file_len = expect_scales_off
        .checked_add(hdr.total_rows)
        .ok_or_else(|| FormatError::Contract("Q4PLES1 file size overflow".to_string()))?;

    if hdr.codes_offset != expect_codes_off || hdr.scales_offset != expect_scales_off {
        return Err(FormatError::Contract(format!(
            "Q4PLES1 header offsets mismatch: got codes={} scales={}, expected codes={expect_codes_off} scales={expect_scales_off}",
            hdr.codes_offset, hdr.scales_offset
        )));
    }
    if file_len != expect_file_len {
        return Err(FormatError::Contract(format!(
            "Q4PLES1 file size {file_len} != expected {expect_file_len}"
        )));
    }
    Ok(shared_meta_bytes as usize)
}

/// Open and fail-closed validate an on-disk `Q4PLES1` binary against its manifest descriptor.
pub fn validate_q4ples1_file(path: &Path, expected: &AuxContainerSpec) -> Result<Q4Ples1Header> {
    validate_q4ples1_spec(expected)?;
    let mut file = File::open(path)?;
    let file_len = file.metadata()?.len();
    if file_len < Q4PLES1_HEADER_BYTES as u64 {
        return Err(FormatError::Contract(format!(
            "truncated Q4PLES1 file `{}`: {file_len} < {Q4PLES1_HEADER_BYTES} bytes",
            expected.file
        )));
    }
    let mut hdr_buf = [0u8; Q4PLES1_HEADER_BYTES];
    file.read_exact(&mut hdr_buf)?;
    let hdr = parse_q4ples1_header(&hdr_buf)?;
    let shared_meta_len = check_header_invariants(&hdr, expected, file_len)?;

    let mut meta_buf = vec![0u8; shared_meta_len];
    file.read_exact(&mut meta_buf)?;
    let got_crc = crc32_ieee(&meta_buf);
    if got_crc != hdr.meta_crc32 {
        return Err(FormatError::Contract(format!(
            "Q4PLES1 metadata CRC32 mismatch: got 0x{got_crc:08x}, expected 0x{:08x}",
            hdr.meta_crc32
        )));
    }
    validate_q4ples1_metadata(
        &meta_buf,
        usize::from(hdr.n_heads),
        usize::from(hdr.head_dim),
    )?;

    if let Some(expected_sha) = &expected.sha256 {
        let got_sha = hex_encode(&sha256_file(path)?);
        if &got_sha != expected_sha {
            return Err(FormatError::Contract(format!(
                "Q4PLES1 sha256 mismatch for `{}`: got {got_sha}, expected {expected_sha}",
                expected.file
            )));
        }
    }
    Ok(hdr)
}
