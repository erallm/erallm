//! Canonical `Q4PLES1\0` fixed-size O(1) RAM PLE table parser, CPU reference decoder,
//! and deterministic Qwen4/Qwen3.8 PLE n-gram token hasher.

use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use erallm_format::{FormatError, Result};

use crate::mmap::MmapFile;
use crate::trellis::{TRELLIS_W15, TRELLIS_W15_DIGEST_U32};

/// Binary magic for RAM-resident split-plane `trellis-w15` PLE tables (`ple_table.bin`).
pub const Q4PLES1_MAGIC: [u8; 8] = *b"Q4PLES1\0";
/// Container format version.
pub const Q4PLES1_VERSION: u16 = 1;
/// TRELLIS window width (`w15`).
pub const Q4PLES1_WINDOW_L: u16 = 15;
/// Per-row scale quantization width (8-bit log-uniform).
pub const Q4PLES1_SCALE_BITS: u16 = 8;
/// Fixed header size in bytes.
pub const Q4PLES1_HEADER_BYTES: usize = 64;
/// Bit 0: per-head OCP FP8 E4M3FN mean + FP32 scale enabled.
pub const Q4PLES1_FLAG_MEAN_FP8: u32 = 1;
/// Bit 1: Valin unit-L2 normalization enabled (`ours_unif_strict` default).
pub const Q4PLES1_FLAG_VALIN_UNIT_NORM: u32 = 2;
/// Bit 2: uniform fresh-bit schedule across coordinates.
pub const Q4PLES1_FLAG_UNIFORM_F: u32 = 4;
/// Maximum bytes per zero-copy GPU codes shard (`< 4 GiB`).
pub const Q4PLES1_MAX_SHARD_BYTES: usize = 3_600_000_000;
/// Maximum GPU buffer shards bound for codes plane (`8 * 3.6 GB = 28.8 GB`, covers 6-bit & 8-bit PLE).
pub const Q4PLES1_MAX_SHARDS: usize = 8;
/// VM page alignment (16 KiB Apple Silicon page size).
pub const Q4PLES1_PAGE_ALIGN: usize = 16_384;
/// Minimum `Q4PLES1\0` code-row width in bytes accepted by runtime decoders (`24` bits).
pub const Q4PLES1_RUNTIME_MIN_CODE_BYTES: usize = 3;
/// Maximum `Q4PLES1\0` code-row width in bytes accepted by runtime decoders (`32768` bits).
pub const Q4PLES1_RUNTIME_MAX_CODE_BYTES: usize = 4096;

/// Enforce the runtime `Q4PLES1\0` code-row width contract (`3..=4096` bytes).
pub fn validate_runtime_q4ples1_code_bytes(code_bytes: usize) -> Result<()> {
    if !(Q4PLES1_RUNTIME_MIN_CODE_BYTES..=Q4PLES1_RUNTIME_MAX_CODE_BYTES).contains(&code_bytes) {
        return Err(FormatError::Contract(format!(
            "Q4PLES1 unsupported runtime code_bytes={code_bytes} (expected {Q4PLES1_RUNTIME_MIN_CODE_BYTES}..={Q4PLES1_RUNTIME_MAX_CODE_BYTES})"
        )));
    }
    Ok(())
}

mod hasher;
pub use hasher::{
    decode_q4ples1_row_bf16_u16, f32_to_bf16_u16, f32_to_fp8_e4m3fn, fp8_e4m3fn_to_f32, ieee_crc32,
    plan_code_shards_checked, validate_ple_row_intervals, validate_ple_row_intervals_checked,
    CodeShardPlanError, PleRowIntervalError, PleTokenHasher, PLE_HEADS_PER_NGRAM, PLE_NGRAM_SIZE,
    PLE_NUM_HEADS,
};

/// Parsed binary header + shared per-head metadata for canonical `Q4PLES1\0` split-plane tables.
#[derive(Clone, Debug, PartialEq)]
pub struct Q4Ples1Header {
    /// Source file path.
    pub path: PathBuf,
    /// Format version (`1`).
    pub version: u16,
    /// Number of n-gram heads (`16`).
    pub num_heads: usize,
    /// Dimension per head (`128` for Qwen4-35B, `160` for Qwen3.8-125B).
    pub head_dim: usize,
    /// TRELLIS window length (`15`).
    pub window_l: u16,
    /// Code bits per row (`code_bytes * 8`).
    pub code_bits: usize,
    /// Code bytes per row (`32`, `48`, `64`, `88`, `96`, etc.).
    pub code_bytes: usize,
    /// Per-row scale bits (`8`).
    pub scale_bits: u16,
    /// Bitflags (`Q4PLES1_FLAG_*`).
    pub flags: u32,
    /// Total rows across all 16 heads.
    pub total_rows: usize,
    /// Byte offset where the contiguous `codes` plane starts.
    pub codes_offset: usize,
    /// Byte offset where the contiguous `scales` plane starts.
    pub scales_offset: usize,
    /// Pinned trellis-w15 codebook digest (`0x37f72431`).
    pub trellis_digest: u32,
    /// Post-decode weight scale (`1.0` when header `res1 == 0`).
    pub weight_scale: f32,
    /// IEEE CRC32 of `[64..codes_offset)` shared metadata.
    pub meta_crc32: u32,
    /// Per-head `(mult, mask)` entries verified against [`TRELLIS_W15`].
    pub head_mult_mask: [(u32, u32); 16],
    /// Per-head FP8 E4M3FN mean vectors (`16 * head_dim` bytes).
    pub head_mean_fp8: Vec<u8>,
    /// Per-head FP32 mean scale factors.
    pub head_mean_scale: [f32; 16],
    /// Per-head 8-bit log-uniform scale parameters `(lo, step)`.
    pub head_scale_lo_step: [(f32, f32); 16],
}

fn read_u16_le(bytes: &[u8], off: usize) -> Result<u16> {
    let sl: [u8; 2] = bytes
        .get(off..off + 2)
        .ok_or_else(|| FormatError::Contract("Q4PLES1 truncated u16".into()))?
        .try_into()
        .map_err(|_| FormatError::Contract("Q4PLES1 u16 slice conversion failed".into()))?;
    Ok(u16::from_le_bytes(sl))
}

fn read_u32_le(bytes: &[u8], off: usize) -> Result<u32> {
    let sl: [u8; 4] = bytes
        .get(off..off + 4)
        .ok_or_else(|| FormatError::Contract("Q4PLES1 truncated u32".into()))?
        .try_into()
        .map_err(|_| FormatError::Contract("Q4PLES1 u32 slice conversion failed".into()))?;
    Ok(u32::from_le_bytes(sl))
}

fn read_u64_le(bytes: &[u8], off: usize) -> Result<u64> {
    let sl: [u8; 8] = bytes
        .get(off..off + 8)
        .ok_or_else(|| FormatError::Contract("Q4PLES1 truncated u64".into()))?
        .try_into()
        .map_err(|_| FormatError::Contract("Q4PLES1 u64 slice conversion failed".into()))?;
    Ok(u64::from_le_bytes(sl))
}

struct FixedPleHeader {
    version: u16,
    num_heads: usize,
    head_dim: usize,
    window_l: u16,
    code_bits: usize,
    code_bytes: usize,
    scale_bits: u16,
    flags: u32,
    total_rows: usize,
    codes_offset: usize,
    scales_offset: usize,
    trellis_digest: u32,
    weight_scale: f32,
    meta_crc32: u32,
}

type SharedPleMeta = ([(u32, u32); 16], Vec<u8>, [f32; 16], [(f32, f32); 16]);

fn validate_ple_offsets(
    path: &Path,
    head_dim: usize,
    code_bytes: usize,
    total_rows_u64: u64,
    codes_offset_u64: u64,
    scales_offset_u64: u64,
    file_len: u64,
) -> Result<(usize, usize, usize)> {
    let expected_codes_off = Q4Ples1Header::codes_base_offset(head_dim) as u64;
    if codes_offset_u64 != expected_codes_off || !codes_offset_u64.is_multiple_of(64) {
        return Err(FormatError::Contract(format!(
            "{}: Q4PLES1 codes_offset={codes_offset_u64} != expected {expected_codes_off}",
            path.display()
        )));
    }
    let codes_plane_bytes = total_rows_u64
        .checked_mul(code_bytes as u64)
        .ok_or_else(|| FormatError::Contract("Q4PLES1 codes plane size overflow".into()))?;
    let expected_scales_off = codes_offset_u64
        .checked_add(codes_plane_bytes)
        .ok_or_else(|| FormatError::Contract("Q4PLES1 scales_offset overflow".into()))?;
    if scales_offset_u64 != expected_scales_off {
        return Err(FormatError::Contract(format!(
            "{}: Q4PLES1 scales_offset={scales_offset_u64} != expected {expected_scales_off}",
            path.display()
        )));
    }
    let need_end = scales_offset_u64
        .checked_add(total_rows_u64)
        .ok_or_else(|| FormatError::Contract("Q4PLES1 end offset overflow".into()))?;
    if need_end > file_len {
        return Err(FormatError::Contract(format!(
            "{}: Q4PLES1 planes end {need_end} exceeds file length {file_len}",
            path.display()
        )));
    }
    let codes_offset = usize::try_from(codes_offset_u64)
        .map_err(|_| FormatError::Contract("Q4PLES1 codes_offset overflows usize".into()))?;
    let total_rows = usize::try_from(total_rows_u64)
        .map_err(|_| FormatError::Contract("Q4PLES1 total_rows overflows usize".into()))?;
    let scales_offset = usize::try_from(scales_offset_u64)
        .map_err(|_| FormatError::Contract("Q4PLES1 scales_offset overflows usize".into()))?;
    Ok((total_rows, codes_offset, scales_offset))
}

fn parse_fixed_ple_header(path: &Path, bytes: &[u8], file_len: u64) -> Result<FixedPleHeader> {
    if bytes.len() < Q4PLES1_HEADER_BYTES {
        return Err(FormatError::Contract(format!(
            "{}: file too small for Q4PLES1 header ({} B)",
            path.display(),
            bytes.len()
        )));
    }
    if bytes[..8] != Q4PLES1_MAGIC {
        return Err(FormatError::Contract(format!(
            "{}: bad Q4PLES1 magic {:?}",
            path.display(),
            &bytes[..8]
        )));
    }

    let version = read_u16_le(bytes, 8)?;
    let num_heads = usize::from(read_u16_le(bytes, 10)?);
    let head_dim = usize::from(read_u16_le(bytes, 12)?);
    let window_l = read_u16_le(bytes, 14)?;
    let code_bits = usize::from(read_u16_le(bytes, 16)?);
    let code_bytes = usize::from(read_u16_le(bytes, 18)?);
    let scale_bits = read_u16_le(bytes, 20)?;
    let flags = u32::from(read_u16_le(bytes, 22)?);
    let total_rows_u64 = read_u64_le(bytes, 24)?;
    let codes_offset_u64 = read_u64_le(bytes, 32)?;
    let scales_offset_u64 = read_u64_le(bytes, 40)?;
    let trellis_digest = read_u32_le(bytes, 48)?;
    let res1 = read_u32_le(bytes, 52)?;
    let meta_crc32 = read_u32_le(bytes, 56)?;
    let res2 = read_u32_le(bytes, 60)?;
    if res1 != 0 || res2 != 0 {
        return Err(FormatError::Contract(format!(
            "{}: Q4PLES1 reserved fields must be 0 (got res1=0x{res1:08x}, res2=0x{res2:08x})",
            path.display()
        )));
    }
    let weight_scale = 1.0f32;

    if version != Q4PLES1_VERSION {
        return Err(FormatError::Contract(format!(
            "{}: unsupported Q4PLES1 version {version}",
            path.display()
        )));
    }
    if num_heads != 16 {
        return Err(FormatError::Contract(format!(
            "{}: Q4PLES1 n_heads={num_heads} != 16",
            path.display()
        )));
    }
    if head_dim == 0 || !head_dim.is_multiple_of(32) {
        return Err(FormatError::Contract(format!(
            "{}: Q4PLES1 head_dim={head_dim} must be positive multiple of 32",
            path.display()
        )));
    }
    if window_l != Q4PLES1_WINDOW_L {
        return Err(FormatError::Contract(format!(
            "{}: Q4PLES1 L={window_l} != {Q4PLES1_WINDOW_L}",
            path.display()
        )));
    }
    if !code_bits.is_multiple_of(8) || code_bits != code_bytes * 8 {
        return Err(FormatError::Contract(format!(
            "{}: Q4PLES1 invalid code_bits={code_bits} / code_bytes={code_bytes}",
            path.display()
        )));
    }
    validate_runtime_q4ples1_code_bytes(code_bytes)?;
    if scale_bits != Q4PLES1_SCALE_BITS {
        return Err(FormatError::Contract(format!(
            "{}: Q4PLES1 scale_bits={scale_bits} != {Q4PLES1_SCALE_BITS}",
            path.display()
        )));
    }
    if trellis_digest != TRELLIS_W15_DIGEST_U32 {
        return Err(FormatError::Contract(format!(
            "{}: Q4PLES1 trellis_digest 0x{trellis_digest:08x} != expected 0x{TRELLIS_W15_DIGEST_U32:08x}",
            path.display()
        )));
    }

    let (total_rows, codes_offset, scales_offset) = validate_ple_offsets(
        path,
        head_dim,
        code_bytes,
        total_rows_u64,
        codes_offset_u64,
        scales_offset_u64,
        file_len,
    )?;
    Ok(FixedPleHeader {
        version,
        num_heads,
        head_dim,
        window_l,
        code_bits,
        code_bytes,
        scale_bits,
        flags,
        total_rows,
        codes_offset,
        scales_offset,
        trellis_digest,
        weight_scale,
        meta_crc32,
    })
}

fn parse_shared_ple_metadata(
    path: &Path,
    bytes: &[u8],
    head_dim: usize,
    codes_offset: usize,
    meta_crc32: u32,
) -> Result<SharedPleMeta> {
    if bytes.len() < codes_offset {
        return Err(FormatError::Contract(format!(
            "{}: Q4PLES1 truncated metadata ({} < {codes_offset})",
            path.display(),
            bytes.len()
        )));
    }
    let crc_got = ieee_crc32(&bytes[Q4PLES1_HEADER_BYTES..codes_offset]);
    if crc_got != meta_crc32 {
        return Err(FormatError::Contract(format!(
            "{}: Q4PLES1 metadata CRC32 mismatch: got 0x{crc_got:08x}, expected 0x{meta_crc32:08x}",
            path.display()
        )));
    }

    let mut off = Q4PLES1_HEADER_BYTES;
    let mut head_mult_mask = [(0u32, 0u32); 16];
    for (h, slot) in head_mult_mask.iter_mut().enumerate() {
        let mult = read_u32_le(bytes, off)?;
        let mask = read_u32_le(bytes, off + 4)?;
        if !TRELLIS_W15.contains(&(mult, mask)) {
            return Err(FormatError::Contract(format!(
                "{}: Q4PLES1 head {h} (0x{mult:08x}, 0x{mask:08x}) not in trellis-w15 table",
                path.display()
            )));
        }
        *slot = (mult, mask);
        off += 8;
    }
    let head_mean_fp8 = bytes[off..off + 16 * head_dim].to_vec();
    off += 16 * head_dim;

    let mut head_mean_scale = [0.0f32; 16];
    for (h, slot) in head_mean_scale.iter_mut().enumerate() {
        let ms = f32::from_bits(read_u32_le(bytes, off)?);
        if !ms.is_finite() || ms < 0.0 {
            return Err(FormatError::Contract(format!(
                "{}: Q4PLES1 head {h} invalid mean_scale {ms}",
                path.display()
            )));
        }
        *slot = ms;
        off += 4;
    }

    let mut head_scale_lo_step = [(0.0f32, 0.0f32); 16];
    for (h, slot) in head_scale_lo_step.iter_mut().enumerate() {
        let lo = f32::from_bits(read_u32_le(bytes, off)?);
        let step = f32::from_bits(read_u32_le(bytes, off + 4)?);
        if !lo.is_finite() || !step.is_finite() || step <= 0.0 {
            return Err(FormatError::Contract(format!(
                "{}: Q4PLES1 head {h} invalid scale params ({lo}, {step})",
                path.display()
            )));
        }
        *slot = (lo, step);
        off += 8;
    }
    debug_assert_eq!(off, codes_offset);
    Ok((
        head_mult_mask,
        head_mean_fp8,
        head_mean_scale,
        head_scale_lo_step,
    ))
}

impl Q4Ples1Header {
    /// Return `true` iff `path` begins with `Q4PLES1\0`.
    pub fn is_q4ples1_file(path: &Path) -> bool {
        let Ok(mut f) = File::open(path) else {
            return false;
        };
        let mut magic = [0u8; 8];
        f.read_exact(&mut magic).is_ok() && magic == Q4PLES1_MAGIC
    }

    /// Shared per-head metadata section length in bytes (`2368` for `head_dim = 128`).
    #[inline]
    pub const fn shared_meta_bytes(head_dim: usize) -> usize {
        16 * 8 + 16 * head_dim + 16 * 4 + 16 * 8
    }

    /// Exact start byte offset of the `codes` plane (`2432` for `head_dim = 128`).
    #[inline]
    pub const fn codes_base_offset(head_dim: usize) -> usize {
        Q4PLES1_HEADER_BYTES + Self::shared_meta_bytes(head_dim)
    }

    /// Nominal bits per parameter including 8-bit scale.
    pub fn nominal_bpp(&self) -> f64 {
        ((self.code_bits + usize::from(self.scale_bits)) as f64) / (self.head_dim as f64)
    }

    /// Parse and validate header + shared metadata from `bytes` for a file of total length `file_len`.
    pub fn parse_bytes(path: PathBuf, bytes: &[u8], file_len: u64) -> Result<Self> {
        let f = parse_fixed_ple_header(&path, bytes, file_len)?;
        let (head_mult_mask, head_mean_fp8, head_mean_scale, head_scale_lo_step) =
            parse_shared_ple_metadata(&path, bytes, f.head_dim, f.codes_offset, f.meta_crc32)?;
        Ok(Self {
            path,
            version: f.version,
            num_heads: f.num_heads,
            head_dim: f.head_dim,
            window_l: f.window_l,
            code_bits: f.code_bits,
            code_bytes: f.code_bytes,
            scale_bits: f.scale_bits,
            flags: f.flags,
            total_rows: f.total_rows,
            codes_offset: f.codes_offset,
            scales_offset: f.scales_offset,
            trellis_digest: f.trellis_digest,
            weight_scale: f.weight_scale,
            meta_crc32: f.meta_crc32,
            head_mult_mask,
            head_mean_fp8,
            head_mean_scale,
            head_scale_lo_step,
        })
    }

    /// Read and validate only the header + shared metadata section from disk.
    pub fn read_header(path: &Path) -> Result<Self> {
        let mut f = File::open(path)?;
        let flen = f.metadata()?.len();
        let mut fixed = [0u8; Q4PLES1_HEADER_BYTES];
        f.read_exact(&mut fixed)?;
        if fixed[..8] != Q4PLES1_MAGIC {
            return Err(FormatError::Contract(format!(
                "{}: not a Q4PLES1 file",
                path.display()
            )));
        }
        let head_dim = usize::from(read_u16_le(&fixed, 12)?);
        if head_dim == 0 || head_dim > 4096 || head_dim % 32 != 0 {
            return Err(FormatError::Contract(format!(
                "{}: implausible Q4PLES1 head_dim={head_dim}",
                path.display()
            )));
        }
        let codes_off = Self::codes_base_offset(head_dim);
        let mut buf = vec![0u8; codes_off];
        buf[..Q4PLES1_HEADER_BYTES].copy_from_slice(&fixed);
        f.read_exact(&mut buf[Q4PLES1_HEADER_BYTES..])?;
        Self::parse_bytes(path.to_path_buf(), &buf, flen)
    }

    /// Serialize canonical `Q4PLES1\0` header + shared metadata + split `codes`/`scales` planes.
    pub fn serialize_split_planes(&self, codes: &[u8], scales: &[u8]) -> Result<Vec<u8>> {
        let expect_codes = self
            .total_rows
            .checked_mul(self.code_bytes)
            .ok_or_else(|| FormatError::Contract("Q4PLES1 codes size overflow".into()))?;
        if codes.len() != expect_codes {
            return Err(FormatError::Contract(format!(
                "Q4PLES1 codes len {} != expected {expect_codes}",
                codes.len()
            )));
        }
        if scales.len() != self.total_rows {
            return Err(FormatError::Contract(format!(
                "Q4PLES1 scales len {} != total_rows {}",
                scales.len(),
                self.total_rows
            )));
        }
        let expect_mean_fp8 = 16usize
            .checked_mul(self.head_dim)
            .ok_or_else(|| FormatError::Contract("Q4PLES1 head_mean_fp8 size overflow".into()))?;
        if self.head_mean_fp8.len() != expect_mean_fp8 {
            return Err(FormatError::Contract(
                "Q4PLES1 head_mean_fp8 length mismatch".into(),
            ));
        }
        let codes_off = Self::codes_base_offset(self.head_dim);
        let scales_off = codes_off
            .checked_add(expect_codes)
            .ok_or_else(|| FormatError::Contract("Q4PLES1 scales_off overflow".into()))?;
        let mut meta = Vec::with_capacity(Self::shared_meta_bytes(self.head_dim));
        for &(m, k) in &self.head_mult_mask {
            meta.extend_from_slice(&m.to_le_bytes());
            meta.extend_from_slice(&k.to_le_bytes());
        }
        meta.extend_from_slice(&self.head_mean_fp8);
        for &ms in &self.head_mean_scale {
            meta.extend_from_slice(&ms.to_bits().to_le_bytes());
        }
        for &(lo, st) in &self.head_scale_lo_step {
            meta.extend_from_slice(&lo.to_bits().to_le_bytes());
            meta.extend_from_slice(&st.to_bits().to_le_bytes());
        }
        let crc = ieee_crc32(&meta);
        if self.weight_scale != 1.0 {
            return Err(FormatError::Contract(format!(
                "Q4PLES1 v1 reserved1 must be 0 (weight_scale must be 1.0, got {})",
                self.weight_scale
            )));
        }
        let ws_bits = 0u32;

        let total_len = scales_off
            .checked_add(self.total_rows)
            .ok_or_else(|| FormatError::Contract("Q4PLES1 serialized size overflow".into()))?;
        let mut out = Vec::with_capacity(total_len);
        out.extend_from_slice(&Q4PLES1_MAGIC);
        out.extend_from_slice(&self.version.to_le_bytes());
        out.extend_from_slice(&(self.num_heads as u16).to_le_bytes());
        out.extend_from_slice(&(self.head_dim as u16).to_le_bytes());
        out.extend_from_slice(&self.window_l.to_le_bytes());
        out.extend_from_slice(&(self.code_bits as u16).to_le_bytes());
        out.extend_from_slice(&(self.code_bytes as u16).to_le_bytes());
        out.extend_from_slice(&self.scale_bits.to_le_bytes());
        out.extend_from_slice(&(self.flags as u16).to_le_bytes());
        out.extend_from_slice(&(self.total_rows as u64).to_le_bytes());
        out.extend_from_slice(&(codes_off as u64).to_le_bytes());
        out.extend_from_slice(&(scales_off as u64).to_le_bytes());
        out.extend_from_slice(&self.trellis_digest.to_le_bytes());
        out.extend_from_slice(&ws_bits.to_le_bytes());
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&meta);
        out.extend_from_slice(codes);
        out.extend_from_slice(scales);
        Ok(out)
    }
}

/// Page-aligned zero-copy mmap sub-view descriptor for GPU buffer binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PleMmapView {
    /// Page-aligned (`% 16384 == 0`) byte offset into the mmap file.
    pub page_offset: usize,
    /// Page-aligned (`% 16384 == 0`) length covering `[data_start .. data_end)`.
    pub page_len: usize,
    /// Byte delta (`data_start - page_offset`).
    pub delta: usize,
    /// Exact payload byte length of this shard.
    pub data_len: usize,
}

impl PleMmapView {
    /// Compute page-aligned bounds covering `[off .. off + data_len)`.
    pub const fn from_range(off: usize, data_len: usize) -> Self {
        let page_offset = off & !(Q4PLES1_PAGE_ALIGN - 1);
        let delta = off - page_offset;
        let end_page = (off + data_len).div_ceil(Q4PLES1_PAGE_ALIGN) * Q4PLES1_PAGE_ALIGN;
        let page_len = end_page - page_offset;
        Self {
            page_offset,
            page_len,
            delta,
            data_len,
        }
    }
}

/// Compute `(shard_rows, num_shards)` for sharding a `codes` plane across `1..=8` `< 3.6 GB` shards.
pub fn plan_code_shards(total_rows: usize, code_bytes: usize) -> Result<(usize, usize)> {
    plan_code_shards_checked(total_rows, code_bytes).map_err(|err| {
        FormatError::Contract(match err {
            CodeShardPlanError::RowIndexOverflow { total_rows } => format!(
                "Q4PLES1 total_rows={total_rows} exceeds 32-bit row index limit {}",
                u32::MAX
            ),
            CodeShardPlanError::TotalBytesOverflow => {
                "plan_code_shards: total codes bytes overflow".into()
            }
            CodeShardPlanError::CodeBytesTooLarge { code_bytes } => {
                format!("code_bytes={code_bytes} too large for page-aligned shard")
            }
            CodeShardPlanError::ShardExtentOverflow {
                shard_rows,
                code_bytes,
            } => format!(
                "Q4PLES1 shard byte extent ({shard_rows} * {code_bytes}) exceeds 32-bit offset"
            ),
            CodeShardPlanError::TooManyShards { num_shards, .. } => {
                format!("Q4PLES1 requires {num_shards} shards (> max {Q4PLES1_MAX_SHARDS})")
            }
        })
    })
}

/// RAM-resident O(1) memory-mapped `Q4PLES1\0` PLE table.
#[derive(Debug)]
pub struct Q4Ples1Table {
    /// Parsed header and shared per-head metadata.
    pub header: Q4Ples1Header,
    mmap: MmapFile,
    /// Rows per code shard.
    pub shard_rows: usize,
    /// Number of code shards (`1..=8`).
    pub num_shards: usize,
}

impl Q4Ples1Table {
    /// Open and memory-map a `Q4PLES1\0` file (`ple_table.bin`) with `MADV_WILLNEED`.
    ///
    /// # Safety
    ///
    /// This memory-maps `path`. The caller must guarantee that no process truncates or writes
    /// those files while the returned value (or any slice borrowed from it) is alive; otherwise
    /// reads are undefined behavior.
    #[allow(unsafe_code)]
    pub unsafe fn open(path: &Path) -> Result<Self> {
        // SAFETY: forwarded to the caller by this function's `# Safety` contract.
        let tbl = unsafe { Self::open_lazy(path)? };
        let _ = tbl.mmap.advise_willneed();
        Ok(tbl)
    }

    /// Open and memory-map a `Q4PLES1\0` file with `MADV_RANDOM` without prefaulting pages.
    ///
    /// Call [`Self::warm_pages`] after evicting streamed safetensors shards via
    /// `POSIX_FADV_DONTNEED` so Linux 62 GiB host RAM page-cache pressure stays bounded.
    ///
    /// # Safety
    ///
    /// This memory-maps `path`. The caller must guarantee that no process truncates or writes
    /// those files while the returned value (or any slice borrowed from it) is alive; otherwise
    /// reads are undefined behavior.
    #[allow(unsafe_code)]
    pub unsafe fn open_lazy(path: &Path) -> Result<Self> {
        // SAFETY: forwarded to the caller by this function's `# Safety` contract.
        let mmap = unsafe { MmapFile::open(path)? };
        let _ = mmap.advise_random();
        let bytes = mmap.as_bytes();
        let header = Q4Ples1Header::parse_bytes(path.to_path_buf(), bytes, bytes.len() as u64)?;
        let (shard_rows, num_shards) = plan_code_shards(header.total_rows, header.code_bytes)?;
        Ok(Self {
            header,
            mmap,
            shard_rows,
            num_shards,
        })
    }

    /// Total memory-mapped `Q4PLES1\0` file size in bytes.
    #[inline]
    pub fn file_bytes(&self) -> usize {
        self.mmap.as_bytes().len()
    }

    /// Synchronously fault every 4 KiB page of the mapped `Q4PLES1\0` table into host RAM.
    pub fn warm_pages(&self) {
        let _ = self.mmap.advise_random();
        let bytes = self.mmap.as_bytes();
        let mut acc: u64 = 0;
        let mut off = 0usize;
        while off < bytes.len() {
            acc = acc.wrapping_add(u64::from(bytes[off]));
            off += 4096;
        }
        if let Some(&last) = bytes.last() {
            acc = acc.wrapping_add(u64::from(last));
        }
        std::hint::black_box(acc);
    }

    /// Borrow the raw code slice `[code_bytes]` for `row`.
    pub fn row_codes_slice(&self, row: usize) -> Result<&[u8]> {
        if row >= self.header.total_rows {
            return Err(FormatError::Contract(format!(
                "Q4Ples1Table row {row} >= total_rows {}",
                self.header.total_rows
            )));
        }
        let off = self.header.codes_offset + row * self.header.code_bytes;
        Ok(&self.mmap.as_bytes()[off..off + self.header.code_bytes])
    }

    /// Read the 8-bit log-uniform scale index for `row`.
    pub fn row_scale_u8(&self, row: usize) -> Result<u8> {
        if row >= self.header.total_rows {
            return Err(FormatError::Contract(format!(
                "Q4Ples1Table row {row} >= total_rows {}",
                self.header.total_rows
            )));
        }
        Ok(self.mmap.as_bytes()[self.header.scales_offset + row])
    }

    /// Page-aligned zero-copy views for the `1..=4` `codes` plane shards.
    pub fn code_shard_views(&self) -> Vec<PleMmapView> {
        let mut views = Vec::with_capacity(self.num_shards);
        let cb = self.header.code_bytes;
        for s in 0..self.num_shards {
            let r0 = s * self.shard_rows;
            let r1 = ((s + 1) * self.shard_rows).min(self.header.total_rows);
            views.push(PleMmapView::from_range(
                self.header.codes_offset + r0 * cb,
                (r1 - r0) * cb,
            ));
        }
        views
    }

    /// Single page-aligned zero-copy view for the contiguous `scales` plane.
    pub fn scale_plane_view(&self) -> PleMmapView {
        PleMmapView::from_range(self.header.scales_offset, self.header.total_rows)
    }

    /// CPU reference decode of `(head, row)` into nearest-even BF16 `u16` values.
    pub fn decode_row_bf16_u16(&self, head: usize, row: usize) -> Result<Vec<u16>> {
        if head >= self.header.num_heads {
            return Err(FormatError::Contract(format!(
                "PLE head {head} >= num_heads {}",
                self.header.num_heads
            )));
        }
        let hd = self.header.head_dim;
        let (mult, mask) = self.header.head_mult_mask[head];
        let (lo, step) = self.header.head_scale_lo_step[head];
        let mu_fp8 = &self.header.head_mean_fp8[head * hd..(head + 1) * hd];
        let mu_scale = self.header.head_mean_scale[head];
        decode_q4ples1_row_bf16_u16(
            self.row_codes_slice(row)?,
            self.row_scale_u8(row)?,
            hd,
            mult,
            mask,
            lo,
            step,
            mu_fp8,
            mu_scale,
            self.header.flags,
        )
    }

    /// CPU reference decode of `(head, row)` into BF16-rounded `f32` * `weight_scale`.
    pub fn decode_row_f32(&self, head: usize, row: usize) -> Result<Vec<f32>> {
        let u16s = self.decode_row_bf16_u16(head, row)?;
        Ok(u16s
            .into_iter()
            .map(|b| f32::from_bits(u32::from(b) << 16) * self.header.weight_scale)
            .collect())
    }
}
