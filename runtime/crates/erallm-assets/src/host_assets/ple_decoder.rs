//! Host-RAM `Q4PLES1\0` PLE decoder and stateful 16-head EOS-aware sequence hasher.

use std::path::Path;

use erallm_format::{FormatError, Result};
use rayon::prelude::*;

use crate::ple::{
    f32_to_bf16_u16, fp8_e4m3fn_to_f32, PleTokenHasher, Q4Ples1Header, Q4Ples1Table,
    Q4PLES1_FLAG_MEAN_FP8, Q4PLES1_FLAG_VALIN_UNIT_NORM,
};
use crate::trellis::{bf16_to_f32, decode_hash_mask_w15, f16_to_f32};

/// Standard Qwen4-35B / Qwen3.8 PLE multiplicative mixing primes.
pub const DEFAULT_PLE_MULTS: [i64; 3] = [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071];

/// Standard Qwen4 16-head PLE prime moduli (`8` bigram + `8` trigram).
pub const DEFAULT_PLE_HEAD_SIZES: [i64; 16] = [
    10_000_019, 10_000_079, 10_000_103, 10_000_121, 10_000_139, 10_000_141, 10_000_169, 10_000_189,
    10_000_223, 10_000_229, 10_000_247, 10_000_253, 10_000_261, 10_000_271, 10_000_303, 10_000_339,
];

/// Standard Qwen4 16-head cumulative row offsets matching [`DEFAULT_PLE_HEAD_SIZES`].
pub const DEFAULT_PLE_HEAD_OFFSETS: [i64; 16] = [
    0,
    10_000_019,
    20_000_098,
    30_000_201,
    40_000_322,
    50_000_461,
    60_000_602,
    70_000_771,
    80_000_960,
    90_001_183,
    100_001_412,
    110_001_659,
    120_001_912,
    130_002_173,
    140_002_444,
    150_002_747,
];

/// Stateful EOS-aware 16-head PLE sequence hasher matching `q4ples1_cpu.cpp::PleTokenHasher`
/// bit-for-bit across segment boundaries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PleSequenceHasher {
    hasher: PleTokenHasher,
    seg_pos: usize,
    prev1: u32,
    prev2: u32,
}

impl PleSequenceHasher {
    /// Wrap a validated [`PleTokenHasher`] with fresh EOS-initialized sequence state.
    pub fn new(hasher: PleTokenHasher) -> Self {
        let eos = hasher.eos_id;
        Self {
            hasher,
            seg_pos: 0,
            prev1: eos,
            prev2: eos,
        }
    }

    /// Construct using standard Qwen4-35B PLE primes, head sizes, offsets, `eos_id = 248044`, `vocab = 248320`.
    pub fn default_qwen4() -> Result<Self> {
        let hasher = PleTokenHasher::new(
            DEFAULT_PLE_MULTS,
            DEFAULT_PLE_HEAD_SIZES,
            DEFAULT_PLE_HEAD_OFFSETS,
            248_044,
            248_320,
        )?;
        Ok(Self::new(hasher))
    }

    /// Reset running `(seg_pos, prev1, prev2)` state to the start of a new sequence.
    pub fn reset(&mut self) {
        self.seg_pos = 0;
        self.prev1 = self.hasher.eos_id;
        self.prev2 = self.hasher.eos_id;
    }

    /// Advance by one token and return the 16 global PLE row indices.
    pub fn step_token(&mut self, token_id: u32) -> Result<[i64; 16]> {
        let p1 = (self.seg_pos >= 1).then_some(self.prev1);
        let p2 = (self.seg_pos >= 2).then_some(self.prev2);
        let rows = self.hasher.hash_rows(token_id, p1, p2)?;
        if token_id == self.hasher.eos_id {
            self.seg_pos = 0;
            self.prev2 = self.hasher.eos_id;
            self.prev1 = self.hasher.eos_id;
        } else {
            self.prev2 = self.prev1;
            self.prev1 = token_id;
            self.seg_pos += 1;
        }
        Ok(rows)
    }

    /// Advance across a sequence slice, returning `[token_ids.len()][16]` global row indices.
    pub fn step_sequence(&mut self, token_ids: &[u32]) -> Result<Vec<[i64; 16]>> {
        let mut out = Vec::with_capacity(token_ids.len());
        for &tok in token_ids {
            out.push(self.step_token(tok)?);
        }
        Ok(out)
    }
}

/// Build the 32,768-entry unit-RMS FP32 LUT for one `trellis-w15` `(mult, mask)` pair
/// (bit-for-bit parity with `q4ples1_cpu.cpp::build_trellis_w15_unit_lut`).
pub fn build_trellis_w15_unit_lut(mult: u32, mask: u32) -> Result<Vec<f32>> {
    let mut vals = vec![0.0f64; 32_768];
    let mut sum_sq = 0.0f64;
    for (cw, slot) in vals.iter_mut().enumerate() {
        let h_bits = decode_hash_mask_w15(cw as u16, mult, mask);
        let v = f64::from(f16_to_f32(h_bits));
        if !v.is_finite() {
            return Err(FormatError::Contract(format!(
                "non-finite trellis-w15 LUT entry at cw={cw}"
            )));
        }
        *slot = v;
        sum_sq += v * v;
    }
    let rms = (sum_sq / 32_768.0).sqrt();
    if !rms.is_finite() || rms <= 0.0 {
        return Err(FormatError::Contract(
            "degenerate trellis-w15 (mult, mask) pair with zero RMS".into(),
        ));
    }
    let mut lut = Vec::with_capacity(32_768);
    for v in vals {
        let lf = (v / rms) as f32;
        if !lf.is_finite() {
            return Err(FormatError::Contract(
                "non-finite unit-RMS LUT entry".into(),
            ));
        }
        lut.push(lf);
    }
    Ok(lut)
}

/// High-throughput host-RAM `Q4PLES1\0` decoder backed by memory-mapped split planes,
/// deduplicated 32K-entry unit-RMS FP32 LUTs, and `rayon` parallel batch decoding.
///
/// Supports arbitrary `head_dim` multiples of 32 (`128` for Qwen4-35B, `160` for Qwen3.8-125B).
#[derive(Debug)]
pub struct PleHostEngine {
    table: Q4Ples1Table,
    luts: Vec<Vec<f32>>,
    head_lut_idx: [usize; 16],
    ring_byte_idx: Vec<usize>,
    ring_shift: Vec<u8>,
    mu_f64: Vec<f64>,
    scale_lut_f64: [[f64; 256]; 16],
}

impl PleHostEngine {
    /// Open `ple_table.bin` and precompute all 32K-entry LUTs, bit-ring offsets, means, and scales.
    ///
    /// # Safety
    ///
    /// Memory-maps `path`; see [`Q4Ples1Table::open`] (the file must stay unmodified while the
    /// engine is alive).
    #[allow(unsafe_code)]
    pub unsafe fn open(path: &Path) -> Result<Self> {
        // SAFETY: forwarded to the caller by this function's `# Safety` contract.
        let table = unsafe { Q4Ples1Table::open(path)? };
        Self::from_table(table)
    }

    /// Open `ple_table.bin` without prefaulting OS pages yet; call [`Self::warm_pages`] after
    /// GPU weight upload and `CheckpointBundle::advise_dontneed_all()`.
    ///
    /// # Safety
    ///
    /// Memory-maps `path`; see [`Q4Ples1Table::open_lazy`] (the file must stay unmodified while
    /// the engine is alive).
    #[allow(unsafe_code)]
    pub unsafe fn open_lazy(path: &Path) -> Result<Self> {
        // SAFETY: forwarded to the caller by this function's `# Safety` contract.
        let table = unsafe { Q4Ples1Table::open_lazy(path)? };
        Self::from_table(table)
    }

    /// Build a [`PleHostEngine`] around an already-opened [`Q4Ples1Table`].
    pub fn from_table(table: Q4Ples1Table) -> Result<Self> {
        let hdr = &table.header;
        let hd = hdr.head_dim;
        let code_bits = hdr.code_bits as u64;
        let hd_u64 = hd as u64;
        if hdr.code_bytes < 3 || hdr.code_bytes > 4096 {
            return Err(FormatError::Contract(format!(
                "PleHostEngine unsupported code_bytes={} (expected 3..=4096)",
                hdr.code_bytes
            )));
        }

        let mut ring_byte_idx = Vec::with_capacity(hd);
        let mut ring_shift = Vec::with_capacity(hd);
        for d in 0..hd {
            let end_bit = ((d as u64 + 1) * code_bits) / hd_u64;
            let adj_bit = end_bit + 1;
            ring_byte_idx.push((adj_bit >> 3) as usize);
            ring_shift.push((9 - (adj_bit & 7)) as u8);
        }

        let mut uniq_pairs: Vec<(u32, u32)> = Vec::new();
        let mut luts: Vec<Vec<f32>> = Vec::new();
        let mut head_lut_idx = [0usize; 16];
        let mut mu_f64 = vec![0.0f64; 16 * hd];
        let mut scale_lut_f64 = [[0.0f64; 256]; 16];

        for h in 0..16usize {
            let pair = hdr.head_mult_mask[h];
            let idx = if let Some(pos) = uniq_pairs.iter().position(|&p| p == pair) {
                pos
            } else {
                let lut = build_trellis_w15_unit_lut(pair.0, pair.1)?;
                uniq_pairs.push(pair);
                luts.push(lut);
                luts.len() - 1
            };
            head_lut_idx[h] = idx;

            let mu_sc = hdr.head_mean_scale[h];
            let (lo, step) = hdr.head_scale_lo_step[h];
            if !mu_sc.is_finite() || !lo.is_finite() || !step.is_finite() || step < 0.0 {
                return Err(FormatError::Contract(format!(
                    "PleHostEngine head {h} has invalid metadata (mu_sc={mu_sc}, lo={lo}, step={step})"
                )));
            }
            for d in 0..hd {
                let raw = hdr.head_mean_fp8[h * hd + d];
                let v_f32 = if mu_sc == 0.0 {
                    0.0f32
                } else {
                    fp8_e4m3fn_to_f32(raw) * mu_sc
                };
                if !v_f32.is_finite() {
                    return Err(FormatError::Contract(format!(
                        "PleHostEngine head {h} dim {d} non-finite FP8 mean"
                    )));
                }
                mu_f64[h * hd + d] = f64::from(v_f32);
            }
            for (s_idx, slot) in scale_lut_f64[h].iter_mut().enumerate() {
                let e_f32 = (lo + (s_idx as f32) * step).exp();
                if !e_f32.is_finite() {
                    return Err(FormatError::Contract(format!(
                        "PleHostEngine head {h} scale[{s_idx}] expf overflow"
                    )));
                }
                *slot = f64::from(e_f32);
            }
        }

        Ok(Self {
            table,
            luts,
            head_lut_idx,
            ring_byte_idx,
            ring_shift,
            mu_f64,
            scale_lut_f64,
        })
    }

    /// Borrow parsed `Q4PLES1\0` header.
    #[inline]
    pub fn header(&self) -> &Q4Ples1Header {
        &self.table.header
    }

    /// Borrow underlying memory-mapped [`Q4Ples1Table`].
    #[inline]
    pub fn table(&self) -> &Q4Ples1Table {
        &self.table
    }

    /// Total PLE embedding width across all 16 heads (`16 * head_dim`).
    #[inline]
    pub fn embed_dim(&self) -> usize {
        self.table.header.num_heads * self.table.header.head_dim
    }

    /// Number of deduplicated 32K-entry LUTs stored in RAM.
    #[inline]
    pub fn unique_lut_count(&self) -> usize {
        self.luts.len()
    }

    /// Total mapped `Q4PLES1\0` table footprint in bytes.
    #[inline]
    pub fn file_bytes(&self) -> usize {
        self.table.file_bytes()
    }

    /// Synchronously fault every 4 KiB page of the `Q4PLES1\0` mmap into host RAM.
    pub fn warm_pages(&self) {
        self.table.warm_pages();
    }

    /// O(1) decode of a single `(head, global_row)` into `out_bf16[..head_dim]` (0-ULP vs reference).
    pub fn decode_row_bf16_into(
        &self,
        head: usize,
        global_row: usize,
        out_bf16: &mut [u16],
    ) -> Result<()> {
        let hd = self.table.header.head_dim;
        if head >= 16 {
            return Err(FormatError::Contract(format!(
                "PleHostEngine head {head} >= 16"
            )));
        }
        if out_bf16.len() < hd {
            return Err(FormatError::Contract(format!(
                "PleHostEngine out_bf16 len {} < head_dim {hd}",
                out_bf16.len()
            )));
        }
        let src = self.table.row_codes_slice(global_row)?;
        let scale_idx = self.table.row_scale_u8(global_row)?;
        let cb = src.len();

        let mut ring_stack = [0u8; 264];
        let mut ring_heap = Vec::new();
        let ring: &mut [u8] = if cb <= 256 {
            &mut ring_stack[..cb + 4]
        } else {
            ring_heap.resize(cb + 4, 0u8);
            &mut ring_heap
        };
        ring[0] = src[cb - 2];
        ring[1] = src[cb - 1];
        ring[2..2 + cb].copy_from_slice(src);
        ring[2 + cb] = 0;
        ring[3 + cb] = 0;

        let lut = &self.luts[self.head_lut_idx[head]];
        let mut q_stack = [0.0f64; 256];
        let mut q_heap = Vec::new();
        let q: &mut [f64] = if hd <= 256 {
            &mut q_stack[..hd]
        } else {
            q_heap.resize(hd, 0.0f64);
            &mut q_heap
        };
        let mut norm_sq = 0.0f64;
        for (d, q_slot) in q.iter_mut().enumerate() {
            let bi = self.ring_byte_idx[d];
            let w24 = (u32::from(ring[bi]) << 16)
                | (u32::from(ring[bi + 1]) << 8)
                | u32::from(ring[bi + 2]);
            let st = ((w24 >> self.ring_shift[d]) & 0x7FFF) as usize;
            let val = f64::from(lut[st]);
            *q_slot = val;
            norm_sq += val * val;
        }

        let flags = self.table.header.flags;
        let use_valin = (flags & Q4PLES1_FLAG_VALIN_UNIT_NORM) != 0;
        let use_mean = (flags & Q4PLES1_FLAG_MEAN_FP8) != 0;
        let denom = if use_valin {
            norm_sq.sqrt().max(1e-12f64)
        } else {
            1.0f64
        };
        let alpha = self.scale_lut_f64[head][usize::from(scale_idx)];
        let mu = &self.mu_f64[head * hd..(head + 1) * hd];

        if use_mean {
            for d in 0..hd {
                let q_u = if use_valin { q[d] / denom } else { q[d] };
                let rec = (mu[d] + alpha * q_u) as f32;
                out_bf16[d] = f32_to_bf16_u16(rec);
            }
        } else {
            for d in 0..hd {
                let q_u = if use_valin { q[d] / denom } else { q[d] };
                let rec = (alpha * q_u) as f32;
                out_bf16[d] = f32_to_bf16_u16(rec);
            }
        }
        Ok(())
    }

    /// Decode all 16 heads for one token into `out_bf16[..embed_dim()]`.
    pub fn decode_token_bf16_into(
        &self,
        global_rows_16: &[i64; 16],
        out_bf16: &mut [u16],
    ) -> Result<()> {
        let hd = self.table.header.head_dim;
        let ed = self.embed_dim();
        if out_bf16.len() < ed {
            return Err(FormatError::Contract(format!(
                "PleHostEngine out_bf16 len {} < embed_dim {ed}",
                out_bf16.len()
            )));
        }
        for (h, &row_i64) in global_rows_16.iter().enumerate() {
            let row = usize::try_from(row_i64).map_err(|_| {
                FormatError::Contract(format!("negative PLE row {row_i64} at head {h}"))
            })?;
            self.decode_row_bf16_into(h, row, &mut out_bf16[h * hd..(h + 1) * hd])?;
        }
        Ok(())
    }

    /// Decode a batch of tokens directly into `out_bf16[..global_rows.len() * embed_dim()]`,
    /// parallelizing across tokens with `rayon` for batches of 32+ tokens.
    pub fn decode_batch_bf16_into(
        &self,
        global_rows: &[[i64; 16]],
        out_bf16: &mut [u16],
    ) -> Result<()> {
        let ed = self.embed_dim();
        let need = global_rows
            .len()
            .checked_mul(ed)
            .ok_or_else(|| FormatError::Contract("PleHostEngine batch size overflow".into()))?;
        if out_bf16.len() < need {
            return Err(FormatError::Contract(format!(
                "PleHostEngine decode_batch_bf16_into out len {} < {need}",
                out_bf16.len()
            )));
        }
        let dst = &mut out_bf16[..need];
        if global_rows.len() >= 32 {
            dst.par_chunks_mut(ed)
                .zip(global_rows.par_iter())
                .try_for_each(|(slot, rows16)| self.decode_token_bf16_into(rows16, slot))?;
        } else {
            for (slot, rows16) in dst.chunks_mut(ed).zip(global_rows.iter()) {
                self.decode_token_bf16_into(rows16, slot)?;
            }
        }
        Ok(())
    }

    /// Decode a batch of tokens (`global_rows.len() * 16` rows) in parallel with `rayon`
    /// into BF16 `u16` (`[n_tokens, embed_dim]`).
    pub fn decode_batch_bf16(&self, global_rows: &[[i64; 16]]) -> Result<Vec<u16>> {
        let ed = self.embed_dim();
        let need = global_rows
            .len()
            .checked_mul(ed)
            .ok_or_else(|| FormatError::Contract("PleHostEngine batch size overflow".into()))?;
        let mut out = vec![0u16; need];
        self.decode_batch_bf16_into(global_rows, &mut out)?;
        Ok(out)
    }

    /// Decode a batch of tokens into BF16-rounded FP32 multiplied by `header.weight_scale`.
    pub fn decode_batch_f32(&self, global_rows: &[[i64; 16]]) -> Result<Vec<f32>> {
        let bf16 = self.decode_batch_bf16(global_rows)?;
        let ws = self.table.header.weight_scale;
        Ok(bf16.into_iter().map(|b| bf16_to_f32(b) * ws).collect())
    }
}
