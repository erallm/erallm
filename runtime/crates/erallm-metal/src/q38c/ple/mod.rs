//! Codegen: token embedding and the PLE block (layer 1), semantics = q4ref.embed / ple_forward / ngram_indices.
//!   embed: h_s = bf16(s*q + b) of the 4-bit/8-bit g64 row of token t, tiled over the 4 streams
//!   PLE:   emb = dequant of 16 n-gram rows:
//!          - PR-B RAM-resident O(1) `ours_unif_strict` trellis-w15 (`PLU1`, zero SSD `pread`, GPU `k_ple_spec1_unif`)
//!          key = grouped_rms(W_key emb, nk);  val = W_val emb;  q = grouped_rms(h, nq)
//!          g_s = <key_s, q_s> / sqrt(D);  g_s = sign(g_s) sqrt(max(|g_s|, 1e-6));  gated_s = sigmoid(g_s) val
//!          n = grouped_rms(gated, nc);  conv = silu(w0 n[t-9] + w1 n[t-6] + w2 n[t-3] + w3 n[t])  (dilation 3, K = 4)
//!          h += gated + conv

use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

#[allow(dead_code)]
pub const SLOT: usize = 1600;
/// 16-bit BF16 staging slot size for 125B (`16 heads x 160 dims x 2 B = 5120 B`).
#[allow(dead_code)]
pub const SLOT_BF16: usize = 16 * crate::stq::BF16_NGRAM_ROW_BYTES;
/// RAM-resident trellis-w15 staging slot size: 16 `u32` row IDs (`64 B/tok`, zero SSD `pread`).
pub const SLOT_TRELLIS_IDS: usize = 16 * 4;
/// Vocabulary upper bound matching `embed_tokens` and `lm_head` row counts.
#[allow(dead_code)]
pub const VOCAB_SIZE: usize = crate::eng::V;

/// Staging slot bytes for 4-bit g32 PLE table with given per-head dimension (`128 -> 1280`, `160 -> 1600`).
#[inline]
pub const fn slot_4bit_for(ple_hdim: usize) -> usize {
    16 * (ple_hdim / 2 + (ple_hdim / 32) * 4)
}

/// Staging slot bytes for 16-bit BF16 PLE table with given per-head dimension (`128 -> 4096`, `160 -> 5120`).
#[inline]
pub const fn slot_bf16_for(ple_hdim: usize) -> usize {
    16 * ple_hdim * 2
}

// ---------------------------------------------------------------------------
// Canonical RAM-resident O(1) trellis-w15 PLE split-plane format (`Q4PLES1\0`)
// Matches the `Q4PLES1` container format contract in `format/`.
// ---------------------------------------------------------------------------

pub const Q4PLES1_MAGIC: [u8; 8] = *b"Q4PLES1\0";
pub const Q4PLES1_VERSION: u16 = 1;
pub const Q4PLES1_WINDOW_L: u16 = 15;
pub const Q4PLES1_SCALE_BITS: u16 = 8;
pub const Q4PLES1_HEADER_BYTES: usize = 64;
pub const Q4PLES1_DIGEST_U32: u32 = 0x37f7_2431;
/// Bit 0: per-head FP8 E4M3FN mean + FP32 scale enabled.
pub const Q4PLES1_FLAG_MEAN_FP8: u32 = 1;
/// Bit 1: Valin unit-L2 normalization of trellis-w15 vector enabled (`ours_unif_strict` default).
pub const Q4PLES1_FLAG_VALIN_UNIT_NORM: u32 = 2;
/// Bit 2: uniform fresh-bit schedule across coordinates (set for 2.06/3.06/4.06 bpp, unset for 5.56 bpp).
pub const Q4PLES1_FLAG_UNIFORM_F: u32 = 4;
/// Maximum bytes per zero-copy Metal `codes` shard (`< 4 GiB` so every `local_row * code_bytes` fits in `u32`).
pub const Q4PLES1_MAX_SHARD_BYTES: usize = 3_600_000_000;
/// Maximum Metal buffer shards bound to `k_ple_spec1_unif` (`8 x 3.60 GB = 28.8 GB` max, covering 6-bit & 8-bit PLE).
pub const Q4PLES1_MAX_SHARDS: usize = 8;
/// Apple Silicon VM page alignment for zero-copy `new_buffer_with_bytes_no_copy`.
pub const Q4PLES1_PAGE_ALIGN: usize = 16384;

/// Standard IEEE 802.3 CRC32 (matches Python `zlib.crc32(data) & 0xFFFFFFFF`).
pub fn ieee_crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
        }
    }
    !crc
}

/// Round `f32` to nearest-even BF16 `u16` (matches `q4_35b_ple_compress.py::f32_to_bf16_u16` & MSL `rbf`).
#[inline]
pub fn f32_to_bf16_u16(x: f32) -> u16 {
    let u = x.to_bits();
    let rb = 0x7FFFu32 + ((u >> 16) & 1u32);
    (u.wrapping_add(rb) >> 16) as u16
}

/// Round `f32` to nearest-even BF16 and return as exact `f32` (matches MSL `stq_rbf`).
#[inline]
pub fn rbf_f32(x: f32) -> f32 {
    f32::from_bits((f32_to_bf16_u16(x) as u32) << 16)
}

/// Enforce `table_head_dim == cfg_head_dim` on BF16, affine, and `Q4PLES1\0` PLE loaders.
pub fn validate_ple_head_dim(
    table_hd: usize,
    cfg_hd: usize,
    kind: &str,
    path: &Path,
) -> Result<(), String> {
    if table_hd != cfg_hd {
        return Err(format!(
            "PLE {kind} table {}: head_dim {table_hd} != config ple_head_dim {cfg_hd}",
            path.display()
        ));
    }
    Ok(())
}

/// Native v1 `Q4PLES1` PLE table path declared by `manifest.json` `aux_containers.ple`.
pub fn manifest_ple_path(checkpoint_dir: &Path) -> Result<Option<PathBuf>, String> {
    erallm_runtime::checkpoint::manifest_ple_path(checkpoint_dir)
        .map_err(|e| format!("PLE manifest {}: {e}", checkpoint_dir.display()))
}

/// Exact OCP FP8 E4M3FN (`1-4-3`, bias `7`, max `448.0`, no Inf, `0x7F`/`0xFF` NaN -> `0.0`) decode to `f32`.
/// Bit-identical to `stq_fp8_e4m3fn_to_f32` in `stq_kern.rs`.
#[inline]
pub fn fp8_e4m3fn_to_f32(b: u8) -> f32 {
    let u = b as u32;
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

/// Nearest-value OCP FP8 E4M3FN encoder (matches `encode_fp8_mean_vec` in `q4_35b_ple_compress.py`).
#[allow(dead_code)]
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

/// Binary header + shared per-head metadata for canonical split-plane trellis-w15 PLE (`Q4PLES1\0`).
///
/// Exact layout on disk (matching `q4_35b_ple_compress.py::pack_ple_bin_header`):
///   - `[0..64)`: 64B LE header `<8sHHHHHHHHQQQIIII`:
///     `magic="Q4PLES1\0"`, `version=1`, `n_heads=16`, `head_dim`, `L=15`, `code_bits`, `code_bytes`,
///     `scale_bits=8`, `flags`, `total_rows`, `codes_offset=64+shared_meta`, `scales_offset=codes_offset+total_rows*code_bytes`,
///     `trellis_digest=0x37f72431`, `res1` (optional `weight_scale_bits`, `0 => 1.0`), `crc32` (IEEE CRC32 of metadata), `res2`.
///   - `[64..codes_offset)`: shared metadata (`2368 B` for `D=128`):
///     1. `trellis_pairs[16x2 u32]` (`128 B`)
///     2. `mu_fp8_u8[16*head_dim u8]` (`2048 B` for `D=128`)
///     3. `mu_scale_f32[16 f32]` (`64 B`)
///     4. `scale_lo_step[16x2 f32]` (`128 B`)
///   - `[codes_offset..scales_offset)`: contiguous `codes` plane `[total_rows, code_bytes]` (`u8`)
///   - `[scales_offset..scales_offset + total_rows)`: contiguous `scales` plane `[total_rows]` (`u8`)
#[derive(Clone, Debug, PartialEq)]
pub struct Q4Ples1Header {
    pub path: PathBuf,
    pub version: u16,
    pub num_heads: usize,
    pub head_dim: usize,
    pub window_l: u16,
    pub code_bits: usize,
    pub code_bytes: usize,
    pub scale_bits: u16,
    pub flags: u32,
    pub total_rows: usize,
    pub codes_offset: usize,
    pub scales_offset: usize,
    pub trellis_digest: u32,
    pub weight_scale: f32,
    pub meta_crc32: u32,
    pub head_mult_mask: [(u32, u32); 16],
    pub head_mean_fp8: Vec<u8>,
    pub head_mean_scale: [f32; 16],
    pub head_scale_lo_step: [(f32, f32); 16],
}

impl Q4Ples1Header {
    pub fn is_q4ples1_file(path: &Path) -> bool {
        let Ok(mut f) = File::open(path) else {
            return false;
        };
        let mut magic = [0u8; 8];
        f.read_exact(&mut magic).is_ok() && magic == Q4PLES1_MAGIC
    }

    #[inline]
    pub const fn shared_meta_bytes(head_dim: usize) -> usize {
        16 * 8 + 16 * head_dim + 16 * 4 + 16 * 8
    }

    #[inline]
    pub const fn codes_base_offset(head_dim: usize) -> usize {
        Q4PLES1_HEADER_BYTES + Self::shared_meta_bytes(head_dim)
    }

    #[allow(dead_code)]
    pub fn nominal_bpp(&self) -> f64 {
        ((self.code_bits + self.scale_bits as usize) as f64) / (self.head_dim as f64)
    }

    pub fn parse_bytes(path: PathBuf, bytes: &[u8], file_len: u64) -> Result<Self, String> {
        if bytes.len() < Q4PLES1_HEADER_BYTES {
            return Err(format!(
                "{}: file too small for Q4PLES1 header ({} B)",
                path.display(),
                bytes.len()
            ));
        }
        if bytes[..8] != Q4PLES1_MAGIC {
            return Err(format!(
                "{}: bad Q4PLES1 magic {:?}",
                path.display(),
                &bytes[..8]
            ));
        }
        let u16_at = |o: usize| u16::from_le_bytes(bytes[o..o + 2].try_into().unwrap());
        let u32_at = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
        let u64_at = |o: usize| u64::from_le_bytes(bytes[o..o + 8].try_into().unwrap());
        let f32_at = |o: usize| f32::from_bits(u32_at(o));

        let version = u16_at(8);
        let num_heads = u16_at(10) as usize;
        let head_dim = u16_at(12) as usize;
        let window_l = u16_at(14);
        let code_bits = u16_at(16) as usize;
        let code_bytes = u16_at(18) as usize;
        let scale_bits = u16_at(20);
        let flags = u16_at(22) as u32;
        let total_rows_u64 = u64_at(24);
        let codes_offset_u64 = u64_at(32);
        let scales_offset_u64 = u64_at(40);
        let trellis_digest = u32_at(48);
        let res1 = u32_at(52);
        let meta_crc32 = u32_at(56);
        let res2 = u32_at(60);
        if res1 != 0 || res2 != 0 {
            return Err(format!(
                "{}: Q4PLES1 reserved fields must be 0 (got res1=0x{res1:08x}, res2=0x{res2:08x})",
                path.display()
            ));
        }
        let weight_scale = 1.0f32;

        if version != Q4PLES1_VERSION {
            return Err(format!(
                "{}: unsupported Q4PLES1 version {version}",
                path.display()
            ));
        }
        if num_heads != 16 {
            return Err(format!(
                "{}: Q4PLES1 n_heads={num_heads} != 16",
                path.display()
            ));
        }
        if head_dim == 0 || !head_dim.is_multiple_of(32) {
            return Err(format!(
                "{}: Q4PLES1 head_dim={head_dim} must be positive multiple of 32",
                path.display()
            ));
        }
        if window_l != Q4PLES1_WINDOW_L {
            return Err(format!(
                "{}: Q4PLES1 L={window_l} != {Q4PLES1_WINDOW_L}",
                path.display()
            ));
        }
        if code_bits % 8 != 0 || code_bytes < 3 || code_bits != code_bytes * 8 {
            return Err(format!(
                "{}: Q4PLES1 invalid code_bits={code_bits} / code_bytes={code_bytes}",
                path.display()
            ));
        }
        if scale_bits != Q4PLES1_SCALE_BITS {
            return Err(format!(
                "{}: Q4PLES1 scale_bits={scale_bits} != {Q4PLES1_SCALE_BITS}",
                path.display()
            ));
        }
        if trellis_digest != Q4PLES1_DIGEST_U32 {
            return Err(format!(
                "{}: Q4PLES1 trellis_digest 0x{trellis_digest:08x} != expected 0x{Q4PLES1_DIGEST_U32:08x}",
                path.display()
            ));
        }
        if !weight_scale.is_finite() || weight_scale <= 0.0 {
            return Err(format!(
                "{}: Q4PLES1 invalid weight_scale={weight_scale}",
                path.display()
            ));
        }

        let expected_codes_off = Self::codes_base_offset(head_dim) as u64;
        if codes_offset_u64 != expected_codes_off || codes_offset_u64 % 64 != 0 {
            return Err(format!(
                "{}: Q4PLES1 codes_offset={codes_offset_u64} != expected {expected_codes_off}",
                path.display()
            ));
        }
        let codes_plane_bytes = total_rows_u64
            .checked_mul(code_bytes as u64)
            .ok_or_else(|| format!("{}: Q4PLES1 codes plane size overflow", path.display()))?;
        let expected_scales_off = codes_offset_u64
            .checked_add(codes_plane_bytes)
            .ok_or_else(|| format!("{}: Q4PLES1 scales_offset overflow", path.display()))?;
        if scales_offset_u64 != expected_scales_off {
            return Err(format!(
                "{}: Q4PLES1 scales_offset={scales_offset_u64} != expected {expected_scales_off}",
                path.display()
            ));
        }
        let need_end = scales_offset_u64
            .checked_add(total_rows_u64)
            .ok_or_else(|| format!("{}: Q4PLES1 end offset overflow", path.display()))?;
        if need_end > file_len {
            return Err(format!(
                "{}: Q4PLES1 planes end {need_end} exceeds file length {file_len}",
                path.display()
            ));
        }
        let codes_offset = codes_offset_u64 as usize;
        if bytes.len() < codes_offset {
            return Err(format!(
                "{}: Q4PLES1 truncated metadata ({} < {codes_offset})",
                path.display(),
                bytes.len()
            ));
        }

        let meta_slice = &bytes[Q4PLES1_HEADER_BYTES..codes_offset];
        let crc_got = ieee_crc32(meta_slice);
        if crc_got != meta_crc32 {
            return Err(format!(
                "{}: Q4PLES1 metadata CRC32 mismatch: got 0x{crc_got:08x}, expected 0x{meta_crc32:08x}",
                path.display()
            ));
        }

        // Exact Python order: trellis_pairs -> mu_fp8_u8 -> mu_scale_f32 -> scale_lo_step
        let mut off = Q4PLES1_HEADER_BYTES;
        let mut head_mult_mask = [(0u32, 0u32); 16];
        for h in 0..16 {
            let mult = u32_at(off);
            let mask = u32_at(off + 4);
            if !crate::stq::TRELLIS_W15.contains(&(mult, mask)) {
                return Err(format!(
                    "{}: Q4PLES1 head {h} (mult=0x{mult:08x}, mask=0x{mask:08x}) not in canonical trellis-w15 table",
                    path.display()
                ));
            }
            head_mult_mask[h] = (mult, mask);
            off += 8;
        }
        let head_mean_fp8 = bytes[off..off + 16 * head_dim].to_vec();
        off += 16 * head_dim;
        let mut head_mean_scale = [0.0f32; 16];
        for h in 0..16 {
            let ms = f32_at(off);
            if !ms.is_finite() || ms < 0.0 {
                return Err(format!(
                    "{}: Q4PLES1 head {h} invalid mean_scale {ms}",
                    path.display()
                ));
            }
            head_mean_scale[h] = ms;
            off += 4;
        }
        let mut head_scale_lo_step = [(0.0f32, 0.0f32); 16];
        for h in 0..16 {
            let lo = f32_at(off);
            let step = f32_at(off + 4);
            if !lo.is_finite() || !step.is_finite() || step < 0.0 {
                return Err(format!(
                    "{}: Q4PLES1 head {h} invalid scale params ({lo}, {step})",
                    path.display()
                ));
            }
            head_scale_lo_step[h] = (lo, step);
            off += 8;
        }
        debug_assert_eq!(off, codes_offset);

        let total_rows = usize::try_from(total_rows_u64)
            .map_err(|_| format!("{}: Q4PLES1 total_rows exceeds usize", path.display()))?;
        let scales_offset = usize::try_from(scales_offset_u64)
            .map_err(|_| format!("{}: Q4PLES1 scales_offset exceeds usize", path.display()))?;

        Ok(Self {
            path,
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
            head_mult_mask,
            head_mean_fp8,
            head_mean_scale,
            head_scale_lo_step,
        })
    }

    pub fn read_header(path: &Path) -> Result<Self, String> {
        let mut f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let flen = f
            .metadata()
            .map_err(|e| format!("stat {}: {e}", path.display()))?
            .len();
        let mut fixed = [0u8; Q4PLES1_HEADER_BYTES];
        f.read_exact(&mut fixed)
            .map_err(|e| format!("read Q4PLES1 header {}: {e}", path.display()))?;
        if fixed[..8] != Q4PLES1_MAGIC {
            return Err(format!("{}: not a Q4PLES1 file", path.display()));
        }
        let head_dim = u16::from_le_bytes(fixed[12..14].try_into().unwrap()) as usize;
        if head_dim == 0 || head_dim > 4096 || head_dim % 32 != 0 {
            return Err(format!(
                "{}: implausible Q4PLES1 head_dim={head_dim}",
                path.display()
            ));
        }
        let codes_off = Self::codes_base_offset(head_dim);
        let mut buf = vec![0u8; codes_off];
        buf[..Q4PLES1_HEADER_BYTES].copy_from_slice(&fixed);
        f.read_exact(&mut buf[Q4PLES1_HEADER_BYTES..])
            .map_err(|e| format!("read Q4PLES1 metadata {}: {e}", path.display()))?;
        Self::parse_bytes(path.to_path_buf(), &buf, flen)
    }

    /// Parse and validate a `Q4PLES1\0` header directly against an already-mapped file slice
    /// so header validation and mmap payload extents share one open file descriptor (R14-B1).
    pub fn parse_mmap(path: PathBuf, mmap: &[u8]) -> Result<Self, String> {
        if mmap.len() < Q4PLES1_HEADER_BYTES {
            return Err(format!(
                "{}: Q4PLES1 file too short ({} bytes < {Q4PLES1_HEADER_BYTES})",
                path.display(),
                mmap.len()
            ));
        }
        if mmap[..8] != Q4PLES1_MAGIC {
            return Err(format!("{}: not a Q4PLES1 file", path.display()));
        }
        let head_dim = u16::from_le_bytes(mmap[12..14].try_into().unwrap()) as usize;
        if head_dim == 0 || head_dim > 4096 || head_dim % 32 != 0 {
            return Err(format!(
                "{}: implausible Q4PLES1 head_dim={head_dim}",
                path.display()
            ));
        }
        let codes_off = Self::codes_base_offset(head_dim);
        if codes_off > mmap.len() {
            return Err(format!(
                "{}: Q4PLES1 metadata truncated ({} < {codes_off})",
                path.display(),
                mmap.len()
            ));
        }
        Self::parse_bytes(path, &mmap[..codes_off], mmap.len() as u64)
    }

    /// Serialize canonical `Q4PLES1\0` header + shared metadata + split `codes`/`scales` planes.
    #[allow(dead_code)]
    pub fn serialize_split_planes(&self, codes: &[u8], scales: &[u8]) -> Result<Vec<u8>, String> {
        let expect_codes = self
            .total_rows
            .checked_mul(self.code_bytes)
            .ok_or("serialize_split_planes: codes size overflow")?;
        if codes.len() != expect_codes {
            return Err(format!(
                "Q4PLES1 codes len {} != total_rows({}) * code_bytes({}) = {expect_codes}",
                codes.len(),
                self.total_rows,
                self.code_bytes
            ));
        }
        if scales.len() != self.total_rows {
            return Err(format!(
                "Q4PLES1 scales len {} != total_rows({})",
                scales.len(),
                self.total_rows
            ));
        }
        if self.head_mean_fp8.len() != 16 * self.head_dim {
            return Err(format!(
                "Q4PLES1 head_mean_fp8 len {} != {}",
                self.head_mean_fp8.len(),
                16 * self.head_dim
            ));
        }
        let codes_off = Self::codes_base_offset(self.head_dim);
        let scales_off = codes_off + expect_codes;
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
        debug_assert_eq!(meta.len(), Self::shared_meta_bytes(self.head_dim));
        let crc = ieee_crc32(&meta);
        if self.weight_scale != 1.0 {
            return Err(format!(
                "Q4PLES1 v1 reserved1 must be 0 (weight_scale must be 1.0, got {})",
                self.weight_scale
            ));
        }
        let ws_bits = 0u32;

        let mut out = Vec::with_capacity(scales_off + self.total_rows);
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
        debug_assert_eq!(out.len(), Q4PLES1_HEADER_BYTES);
        out.extend_from_slice(&meta);
        out.extend_from_slice(codes);
        out.extend_from_slice(scales);
        Ok(out)
    }
}

mod ngram;
mod table;
#[cfg(test)]
mod tests;

pub use ngram::{emb_q_msl, ple_msl, ple_msl_cfg, Ngram, K_ARGMAX_MSL};
pub use table::{
    decode_q4ples1_row_bf16_u16, decode_q4ples1_row_f32, decode_q4ples1_row_f32_gpu_sim,
    pack_q4ples1_codes, plan_code_shards, validate_token, validate_tokens, PleMmapView,
    Q4Ples1Table,
};
