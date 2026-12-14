use super::*;

/// Page-aligned zero-copy mmap sub-view descriptor for Metal `new_buffer_with_bytes_no_copy`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PleMmapView {
    /// Page-aligned (`% 16384 == 0`) byte offset into the mmap file.
    pub page_offset: usize,
    /// Page-aligned (`% 16384 == 0`) length covering `[data_start .. data_end)` (`< 4 GiB`).
    pub page_len: usize,
    /// Byte delta (`data_start - page_offset == data_start % 16384`) passed to `set_buffer` or shader.
    pub delta: usize,
    /// Exact payload byte length of this plane/shard.
    pub data_len: usize,
}

impl PleMmapView {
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

/// Compute `(shard_rows, num_shards)` for sharding a `codes` plane (`total_rows * code_bytes`)
/// across `1..=8` page-aligned Metal buffers (`< 3.60 GB` each, `shard_rows` multiple of `16384` when sharded).
pub fn plan_code_shards(total_rows: usize, code_bytes: usize) -> Result<(usize, usize), String> {
    if total_rows > u32::MAX as usize {
        return Err(format!(
            "Q4PLES1 total_rows={total_rows} exceeds 32-bit shader row index limit {}",
            u32::MAX
        ));
    }
    let total_codes = total_rows
        .checked_mul(code_bytes)
        .ok_or("plan_code_shards: total codes bytes overflow")?;
    let shard_rows = if total_codes <= Q4PLES1_MAX_SHARD_BYTES {
        total_rows.max(1)
    } else {
        let raw = Q4PLES1_MAX_SHARD_BYTES / code_bytes;
        let aligned = (raw / Q4PLES1_PAGE_ALIGN) * Q4PLES1_PAGE_ALIGN;
        if aligned == 0 {
            return Err(format!(
                "code_bytes={code_bytes} too large for page-aligned shard"
            ));
        }
        aligned
    };
    if (shard_rows as u64).saturating_mul(code_bytes as u64) > u32::MAX as u64 {
        return Err(format!(
            "Q4PLES1 shard byte extent ({shard_rows} * {code_bytes}) exceeds 32-bit shader byte offset"
        ));
    }
    let num_shards = total_rows.max(1).div_ceil(shard_rows);
    if num_shards > Q4PLES1_MAX_SHARDS {
        return Err(format!(
            "Q4PLES1 requires {num_shards} shards (> max {Q4PLES1_MAX_SHARDS}) for total_rows={total_rows}, code_bytes={code_bytes}"
        ));
    }
    Ok((shard_rows, num_shards))
}

/// RAM-resident O(1) mmap loader for canonical split-plane trellis-w15 PLE (`Q4PLES1\0`).
///
/// Shards the contiguous `codes` plane across `1..=8` page-aligned (`16384 B`) Metal buffers
/// (`< 3.60 GB` each, `shard_rows` multiple of `16384`, `delta = codes_offset % 16384` passed to `set_buffer`)
/// and binds the contiguous `scales` plane (`<= 160 MB`) as a single zero-copy Metal buffer.
pub struct Q4Ples1Table {
    pub header: Q4Ples1Header,
    pub mmap: memmap2::Mmap,
    pub shard_rows: usize,
    pub num_shards: usize,
}

impl Q4Ples1Table {
    pub fn open(path: &Path) -> Result<Self, String> {
        let f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mmap =
            unsafe { memmap2::Mmap::map(&f).map_err(|e| format!("mmap {}: {e}", path.display()))? };
        // Parse header directly from the same mmap so replacement races cannot desync header vs map (R14-B1).
        let header = Q4Ples1Header::parse_mmap(path.to_path_buf(), &mmap)?;
        // Hint OS to keep entire compressed table RAM-resident (5.28 - 14.24 GB on 35B; zero SSD pread).
        let _ = mmap.advise(memmap2::Advice::WillNeed);

        let (shard_rows, num_shards) = plan_code_shards(header.total_rows, header.code_bytes)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        let tbl = Self {
            header,
            mmap,
            shard_rows,
            num_shards,
        };
        let check_view = |label: &str, v: PleMmapView| -> Result<(), String> {
            let end = v
                .page_offset
                .checked_add(v.delta)
                .and_then(|x| x.checked_add(v.data_len))
                .ok_or_else(|| format!("{}: {label} view range overflow", path.display()))?;
            if v.page_offset > tbl.mmap.len() || end > tbl.mmap.len() {
                return Err(format!(
                    "{}: {label} view [{}..{end}) exceeds mmap len {}",
                    path.display(),
                    v.page_offset,
                    tbl.mmap.len()
                ));
            }
            Ok(())
        };
        for (i, v) in tbl.code_shard_views().into_iter().enumerate() {
            check_view(&format!("codes shard {i}"), v)?;
        }
        let sview = tbl.scale_plane_view();
        check_view("scales plane", sview)?;
        let scales_end = sview
            .delta
            .checked_add(tbl.header.total_rows)
            .ok_or_else(|| format!("{}: scales shader index overflow", path.display()))?;
        if scales_end > u32::MAX as usize {
            return Err(format!(
                "{}: scales_delta + total_rows ({scales_end}) exceeds 32-bit shader index limit",
                path.display()
            ));
        }
        Ok(tbl)
    }

    /// Raw code bytes `[code_bytes]` for `row`.
    #[allow(dead_code)]
    #[inline]
    pub fn row_codes_slice(&self, row: usize) -> &[u8] {
        assert!(
            row < self.header.total_rows,
            "Q4Ples1Table: row {row} >= total_rows {}",
            self.header.total_rows
        );
        let off = self.header.codes_offset + row * self.header.code_bytes;
        &self.mmap[off..off + self.header.code_bytes]
    }

    /// Raw 8-bit log-uniform scale index for `row`.
    #[allow(dead_code)]
    #[inline]
    pub fn row_scale_u8(&self, row: usize) -> u8 {
        assert!(
            row < self.header.total_rows,
            "Q4Ples1Table: row {row} >= total_rows {}",
            self.header.total_rows
        );
        self.mmap[self.header.scales_offset + row]
    }

    /// Page-aligned zero-copy views for the `1..=8` `codes` plane shards.
    pub fn code_shard_views(&self) -> Vec<PleMmapView> {
        let mut views = Vec::with_capacity(self.num_shards);
        let cb = self.header.code_bytes;
        for s in 0..self.num_shards {
            let r0 = s * self.shard_rows;
            let r1 = ((s + 1) * self.shard_rows).min(self.header.total_rows);
            let off = self.header.codes_offset + r0 * cb;
            let len = (r1 - r0) * cb;
            views.push(PleMmapView::from_range(off, len));
        }
        views
    }

    /// Single page-aligned zero-copy view for the contiguous `scales` plane (`<= 160 MB`).
    pub fn scale_plane_view(&self) -> PleMmapView {
        PleMmapView::from_range(self.header.scales_offset, self.header.total_rows)
    }

    /// CPU reference decode of `(head, row)` into `head_dim` BF16-rounded `f32` values (then `* weight_scale`).
    #[allow(dead_code)]
    pub fn decode_row_f32(&self, head: usize, row: usize) -> Vec<f32> {
        assert!(head < self.header.num_heads);
        let hd = self.header.head_dim;
        let (mult, mask) = self.header.head_mult_mask[head];
        let (lo, step) = self.header.head_scale_lo_step[head];
        let mu_fp8 = &self.header.head_mean_fp8[head * hd..(head + 1) * hd];
        let mu_scale = self.header.head_mean_scale[head];
        decode_q4ples1_row_f32(
            self.row_codes_slice(row),
            self.row_scale_u8(row),
            hd,
            mult,
            mask,
            lo,
            step,
            mu_fp8,
            mu_scale,
            self.header.flags,
            self.header.weight_scale,
        )
    }

    /// CPU reference decode of `(head, row)` into raw nearest-even BF16 `u16` bits (0-ULP vs Python `decode_spec1_rows`).
    #[allow(dead_code)]
    pub fn decode_row_bf16_u16(&self, head: usize, row: usize) -> Vec<u16> {
        assert!(head < self.header.num_heads);
        let hd = self.header.head_dim;
        let (mult, mask) = self.header.head_mult_mask[head];
        let (lo, step) = self.header.head_scale_lo_step[head];
        let mu_fp8 = &self.header.head_mean_fp8[head * hd..(head + 1) * hd];
        let mu_scale = self.header.head_mean_scale[head];
        decode_q4ples1_row_bf16_u16(
            self.row_codes_slice(row),
            self.row_scale_u8(row),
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
}

/// Pure-CPU reference decoder for one split-plane `Q4PLES1\0` row -> BF16 `u16` (0-ULP bit-exact vs Python `decode_spec1_rows`).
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
) -> Vec<u16> {
    let code_bytes = codes.len();
    assert_eq!(mu_fp8.len(), head_dim, "mu_fp8 len mismatch");
    assert!(code_bytes >= 3 && head_dim > 0);
    let code_bits = (code_bytes * 8) as u32;
    let hd_u32 = head_dim as u32;

    let mut q = vec![0.0f64; head_dim];
    let mut norm2 = 0.0f64;
    for d in 0..head_dim {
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
        let w24 =
            ((codes[bpos] as u32) << 16) | ((codes[bpos1] as u32) << 8) | (codes[bpos2] as u32);
        let cw = (w24 >> (9 - sh)) & 0x7FFF;
        let h_bits = crate::stq::decode_hash_mask_w15(cw as u16, mult, mask);
        let qv = crate::stq::f16_to_f32(h_bits) as f64;
        q[d] = qv;
        norm2 += qv * qv;
    }

    let norm = if (flags & Q4PLES1_FLAG_VALIN_UNIT_NORM) != 0 {
        norm2.sqrt().max(1e-12f64)
    } else {
        1.0f64
    };
    let alpha_q = (lo + step * (q_scale as f32)).exp() as f64;
    let use_mean = (flags & Q4PLES1_FLAG_MEAN_FP8) != 0;
    let ms_f64 = mu_scale as f64;

    let mut out = vec![0u16; head_dim];
    for d in 0..head_dim {
        let mu = if use_mean {
            (fp8_e4m3fn_to_f32(mu_fp8[d]) as f64) * ms_f64
        } else {
            0.0f64
        };
        let q_unit = q[d] / norm;
        let rec = (mu + alpha_q * q_unit) as f32;
        out[d] = f32_to_bf16_u16(rec);
    }
    out
}

/// Pure-CPU reference decoder for one split-plane `Q4PLES1\0` row -> nearest-even BF16-rounded `f32` * `weight_scale`.
/// Matches `q4_35b_ple_compress.py::decode_spec1_rows` (`0-ULP` BF16 before `weight_scale`).
#[allow(clippy::too_many_arguments)]
pub fn decode_q4ples1_row_f32(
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
    weight_scale: f32,
) -> Vec<f32> {
    decode_q4ples1_row_bf16_u16(
        codes, q_scale, head_dim, mult, mask, lo, step, mu_fp8, mu_scale, flags,
    )
    .into_iter()
    .map(|b| f32::from_bits((b as u32) << 16) * weight_scale)
    .collect()
}

/// Pure-f32 GPU mirror of `k_ple_spec1_unif` in `stq_kern.rs` (nearest-even BF16 rounding `rbf_f32` + `weight_scale`).
#[allow(dead_code, clippy::too_many_arguments)]
pub fn decode_q4ples1_row_f32_gpu_sim(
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
    weight_scale: f32,
) -> Vec<f32> {
    let code_bytes = codes.len();
    assert_eq!(mu_fp8.len(), head_dim);
    assert!(code_bytes >= 3 && head_dim > 0);
    let code_bits = (code_bytes * 8) as u32;
    let hd_u32 = head_dim as u32;

    let mut q = vec![0.0f32; head_dim];
    let mut norm2 = 0.0f32;
    for d in 0..head_dim {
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
        let w24 =
            ((codes[bpos] as u32) << 16) | ((codes[bpos1] as u32) << 8) | (codes[bpos2] as u32);
        let cw = (w24 >> (9 - sh)) & 0x7FFF;
        let h_bits = crate::stq::decode_hash_mask_w15(cw as u16, mult, mask);
        let qv = crate::stq::f16_to_f32(h_bits);
        q[d] = qv;
        norm2 += qv * qv;
    }

    let inv_norm = if (flags & Q4PLES1_FLAG_VALIN_UNIT_NORM) != 0 {
        1.0f32 / norm2.max(1e-24f32).sqrt()
    } else {
        1.0f32
    };
    let alpha_q = (lo + step * (q_scale as f32)).exp();
    let use_mean = (flags & Q4PLES1_FLAG_MEAN_FP8) != 0;

    let mut out = vec![0.0f32; head_dim];
    for d in 0..head_dim {
        let mu = if use_mean {
            fp8_e4m3fn_to_f32(mu_fp8[d]) * mu_scale
        } else {
            0.0f32
        };
        let q_unit = q[d] * inv_norm;
        out[d] = rbf_f32(mu + alpha_q * q_unit) * weight_scale;
    }
    out
}

/// Pack `fresh_bits[0..head_dim]` (matching `make_fresh(code_bytes*8, head_dim)`) into `[code_bytes]` MSB-first bytes.
#[allow(dead_code)]
pub fn pack_q4ples1_codes(fresh_bits: &[u32], code_bytes: usize, head_dim: usize) -> Vec<u8> {
    assert_eq!(fresh_bits.len(), head_dim);
    let code_bits = code_bytes * 8;
    let mut codes = vec![0u8; code_bytes];
    for d in 0..head_dim {
        let start = (d * code_bits) / head_dim;
        let end = ((d + 1) * code_bits) / head_dim;
        let nb = end - start;
        let val = fresh_bits[d];
        for b in 0..nb {
            let bit = (val >> (nb - 1 - b)) & 1;
            let pos = start + b;
            if bit != 0 {
                codes[pos >> 3] |= 1u8 << (7 - (pos & 7));
            }
        }
    }
    codes
}

/// Reject out-of-range token IDs (including `u32::MAX` sentinel from non-finite / all-`-inf` argmax rows)
/// before any embedding or n-gram lookup can index OOB.
pub fn validate_token(tok: u32, vocab_size: usize, ctx: &str) -> Result<u32, String> {
    if (tok as usize) >= vocab_size {
        return Err(format!(
            "{ctx}: invalid token id {tok} (0x{tok:08x}) >= vocab_size {vocab_size} (non-finite or all--inf logits)"
        ));
    }
    Ok(tok)
}

/// Validate a slice of token IDs against `vocab_size`.
pub fn validate_tokens(toks: &[u32], vocab_size: usize, ctx: &str) -> Result<(), String> {
    for (idx, &t) in toks.iter().enumerate() {
        if (t as usize) >= vocab_size {
            return Err(format!(
                "{ctx}[{idx}]: invalid token id {t} (0x{t:08x}) >= vocab_size {vocab_size} (non-finite or all--inf logits)"
            ));
        }
    }
    Ok(())
}
