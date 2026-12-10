//! Unified host-RAM BF16 / affine-8b / affine-4b embedding table lookup.

use erallm_format::{FormatError, Result};

use crate::ple::f32_to_bf16_u16;
use crate::safetensors::{infer_affine_gs_bits, SafetensorsStore};
use crate::trellis::bf16_to_f32;

/// Internal storage representation for [`EmbedHostTable`].
#[derive(Clone, Debug)]
enum EmbedStorage {
    Bf16 {
        weights: Vec<u16>,
    },
    Affine {
        weight_u32: Vec<u32>,
        scales_bf16: Vec<u16>,
        biases_bf16: Vec<u16>,
        bits: usize,
        group_size: usize,
        k_words: usize,
        n_groups: usize,
    },
}

/// Unified host-RAM embedding table supporting BF16, affine-8b, and affine-4b checkpoints.
#[derive(Clone, Debug)]
pub struct EmbedHostTable {
    vocab_size: usize,
    hidden_size: usize,
    storage: EmbedStorage,
}

fn bytes_to_u16_vec(bytes: &[u8], label: &str) -> Result<Vec<u16>> {
    if !bytes.len().is_multiple_of(2) {
        return Err(FormatError::Contract(format!(
            "{label}: byte length {} not divisible by 2",
            bytes.len()
        )));
    }
    Ok(bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect())
}

fn bytes_to_u32_vec(bytes: &[u8], label: &str) -> Result<Vec<u32>> {
    if !bytes.len().is_multiple_of(4) {
        return Err(FormatError::Contract(format!(
            "{label}: byte length {} not divisible by 4",
            bytes.len()
        )));
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

impl EmbedHostTable {
    /// Load a BF16 or MLX affine-4b/8b embedding table rooted at `base` from `store`
    /// (e.g. `base = "language_model.model.embed_tokens"`).
    pub fn from_store(
        store: &SafetensorsStore,
        base: &str,
        group_size_hint: Option<usize>,
    ) -> Result<Self> {
        let w_name = format!("{base}.weight");
        let w_desc = store.descriptor(&w_name).ok_or_else(|| {
            FormatError::Contract(format!("EmbedHostTable: missing tensor '{w_name}'"))
        })?;
        if w_desc.shape.len() != 2 {
            return Err(FormatError::Contract(format!(
                "EmbedHostTable: '{w_name}' expected 2D shape, got {:?}",
                w_desc.shape
            )));
        }
        let vocab_size = w_desc.shape[0];
        let s_name = format!("{base}.scales");
        let b_name = format!("{base}.biases");

        if w_desc.dtype_name == "BF16" && store.descriptor(&s_name).is_none() {
            let hidden_size = w_desc.shape[1];
            let weights = bytes_to_u16_vec(store.tensor_bytes(&w_name)?, &w_name)?;
            return Self::from_bf16_rows(weights, vocab_size, hidden_size);
        }

        let s_desc = store.descriptor(&s_name).ok_or_else(|| {
            FormatError::Contract(format!(
                "EmbedHostTable: quantized '{w_name}' missing '{s_name}'"
            ))
        })?;
        let b_desc = store.descriptor(&b_name).ok_or_else(|| {
            FormatError::Contract(format!(
                "EmbedHostTable: quantized '{w_name}' missing '{b_name}'"
            ))
        })?;
        if w_desc.dtype_name != "U32" {
            return Err(FormatError::Contract(format!(
                "EmbedHostTable: quantized '{w_name}' expected dtype U32, got {}",
                w_desc.dtype_name
            )));
        }
        if s_desc.dtype_name != "BF16" {
            return Err(FormatError::Contract(format!(
                "EmbedHostTable: '{s_name}' expected dtype BF16, got {}",
                s_desc.dtype_name
            )));
        }
        if b_desc.dtype_name != "BF16" {
            return Err(FormatError::Contract(format!(
                "EmbedHostTable: '{b_name}' expected dtype BF16, got {}",
                b_desc.dtype_name
            )));
        }
        if s_desc.shape.len() != 2 || b_desc.shape != s_desc.shape || s_desc.shape[0] != vocab_size
        {
            return Err(FormatError::Contract(format!(
                "EmbedHostTable: scales/biases shape mismatch ({:?} vs {:?})",
                s_desc.shape, b_desc.shape
            )));
        }
        let wc = w_desc.shape[1];
        let ng = s_desc.shape[1];
        let (group_size, bits) =
            infer_affine_gs_bits(wc, ng, group_size_hint).ok_or_else(|| {
                FormatError::Contract(format!(
                    "EmbedHostTable: cannot infer affine (group_size, bits) from wc={wc}, ng={ng}"
                ))
            })?;
        let hidden_size = ng * group_size;
        let weight_u32 = bytes_to_u32_vec(store.tensor_bytes(&w_name)?, &w_name)?;
        let scales_bf16 = bytes_to_u16_vec(store.tensor_bytes(&s_name)?, &s_name)?;
        let biases_bf16 = bytes_to_u16_vec(store.tensor_bytes(&b_name)?, &b_name)?;
        Self::from_affine(
            weight_u32,
            scales_bf16,
            biases_bf16,
            vocab_size,
            hidden_size,
            bits,
            group_size,
        )
    }

    /// Construct directly from dense row-major BF16 `[vocab_size, hidden_size]` weights.
    pub fn from_bf16_rows(
        weights: Vec<u16>,
        vocab_size: usize,
        hidden_size: usize,
    ) -> Result<Self> {
        let expect = vocab_size.checked_mul(hidden_size).ok_or_else(|| {
            FormatError::Contract(format!(
                "EmbedHostTable BF16 shape overflow: {vocab_size}x{hidden_size}"
            ))
        })?;
        if vocab_size == 0 || hidden_size == 0 || weights.len() != expect {
            return Err(FormatError::Contract(format!(
                "EmbedHostTable BF16 shape mismatch: len={} vs {vocab_size}x{hidden_size}",
                weights.len()
            )));
        }
        Ok(Self {
            vocab_size,
            hidden_size,
            storage: EmbedStorage::Bf16 { weights },
        })
    }

    /// Construct directly from packed MLX affine 4-bit or 8-bit buffers.
    pub fn from_affine(
        weight_u32: Vec<u32>,
        scales_bf16: Vec<u16>,
        biases_bf16: Vec<u16>,
        vocab_size: usize,
        hidden_size: usize,
        bits: usize,
        group_size: usize,
    ) -> Result<Self> {
        if vocab_size == 0 || hidden_size == 0 || (bits != 4 && bits != 8) || group_size == 0 {
            return Err(FormatError::Contract(format!(
                "EmbedHostTable invalid affine params: vocab={vocab_size}, d={hidden_size}, bits={bits}, gs={group_size}"
            )));
        }
        let vpu = 32 / bits;
        if !hidden_size.is_multiple_of(vpu) || !hidden_size.is_multiple_of(group_size) {
            return Err(FormatError::Contract(format!(
                "EmbedHostTable hidden_size={hidden_size} misaligned for bits={bits}/gs={group_size}"
            )));
        }
        let k_words = hidden_size / vpu;
        let n_groups = hidden_size / group_size;
        let expect_w = vocab_size.checked_mul(k_words).ok_or_else(|| {
            FormatError::Contract(format!(
                "EmbedHostTable affine weight shape overflow: {vocab_size}x{k_words}"
            ))
        })?;
        let expect_g = vocab_size.checked_mul(n_groups).ok_or_else(|| {
            FormatError::Contract(format!(
                "EmbedHostTable affine group shape overflow: {vocab_size}x{n_groups}"
            ))
        })?;
        if weight_u32.len() != expect_w
            || scales_bf16.len() != expect_g
            || biases_bf16.len() != expect_g
        {
            return Err(FormatError::Contract(
                "EmbedHostTable affine buffer length mismatch".into(),
            ));
        }
        Ok(Self {
            vocab_size,
            hidden_size,
            storage: EmbedStorage::Affine {
                weight_u32,
                scales_bf16,
                biases_bf16,
                bits,
                group_size,
                k_words,
                n_groups,
            },
        })
    }

    /// Vocabulary size (number of embedding rows).
    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Hidden width per token row.
    #[inline]
    pub fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    /// Storage bit width (`16` for BF16, `8` for affine-8b, `4` for affine-4b).
    #[inline]
    pub fn bits(&self) -> usize {
        match self.storage {
            EmbedStorage::Bf16 { .. } => 16,
            EmbedStorage::Affine { bits, .. } => bits,
        }
    }

    /// Resident host RAM footprint in bytes.
    pub fn nbytes(&self) -> usize {
        match &self.storage {
            EmbedStorage::Bf16 { weights } => weights.len() * 2,
            EmbedStorage::Affine {
                weight_u32,
                scales_bf16,
                biases_bf16,
                ..
            } => weight_u32.len() * 4 + scales_bf16.len() * 2 + biases_bf16.len() * 2,
        }
    }

    /// Lookup `[token_ids.len()]` -> `[token_ids.len(), hidden_size]` BF16 `u16` (exact RNE match
    /// to `CpuRamAffineEmbed::lookup_bf16_u16`).
    pub fn lookup_bf16(&self, token_ids: &[u32], out_bf16: &mut [u16]) -> Result<()> {
        let need = token_ids
            .len()
            .checked_mul(self.hidden_size)
            .ok_or_else(|| {
                FormatError::Contract("EmbedHostTable::lookup_bf16 output length overflow".into())
            })?;
        if out_bf16.len() < need {
            return Err(FormatError::Contract(format!(
                "EmbedHostTable::lookup_bf16 out_bf16 len {} < {need}",
                out_bf16.len()
            )));
        }
        for (t, &tid) in token_ids.iter().enumerate() {
            let row = tid as usize;
            if row >= self.vocab_size {
                return Err(FormatError::Contract(format!(
                    "EmbedHostTable token {tid} >= vocab_size {}",
                    self.vocab_size
                )));
            }
            let dst = &mut out_bf16[t * self.hidden_size..(t + 1) * self.hidden_size];
            match &self.storage {
                EmbedStorage::Bf16 { weights } => {
                    let src = &weights[row * self.hidden_size..(row + 1) * self.hidden_size];
                    dst.copy_from_slice(src);
                }
                EmbedStorage::Affine {
                    weight_u32,
                    scales_bf16,
                    biases_bf16,
                    bits,
                    group_size,
                    k_words,
                    n_groups,
                } => {
                    let vpu = 32 / *bits;
                    let mask = (1u32 << *bits) - 1;
                    let w_row = &weight_u32[row * *k_words..(row + 1) * *k_words];
                    let sc_row = &scales_bf16[row * *n_groups..(row + 1) * *n_groups];
                    let bi_row = &biases_bf16[row * *n_groups..(row + 1) * *n_groups];
                    for (wi, &packed) in w_row.iter().enumerate() {
                        let c0 = wi * vpu;
                        for j in 0..vpu {
                            let col = c0 + j;
                            let g = col / *group_size;
                            let q = ((packed >> (j * *bits)) & mask) as f32;
                            let val = q * bf16_to_f32(sc_row[g]) + bf16_to_f32(bi_row[g]);
                            dst[col] = f32_to_bf16_u16(val);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Lookup `[token_ids.len()]` -> `[token_ids.len(), hidden_size]` BF16-rounded FP32.
    pub fn lookup_f32(&self, token_ids: &[u32], out_f32: &mut [f32]) -> Result<()> {
        let need = token_ids
            .len()
            .checked_mul(self.hidden_size)
            .ok_or_else(|| {
                FormatError::Contract("EmbedHostTable::lookup_f32 output length overflow".into())
            })?;
        if out_f32.len() < need {
            return Err(FormatError::Contract(format!(
                "EmbedHostTable::lookup_f32 out_f32 len {} < {need}",
                out_f32.len()
            )));
        }
        let mut tmp_bf16 = vec![0u16; need];
        self.lookup_bf16(token_ids, &mut tmp_bf16)?;
        for (dst, &bf) in out_f32[..need].iter_mut().zip(tmp_bf16.iter()) {
            *dst = bf16_to_f32(bf);
        }
        Ok(())
    }

    /// Lookup a single token and tile its BF16-rounded FP32 row across `hc_count` hyper-connection streams.
    pub fn lookup_one_hc_f32(
        &self,
        token_id: u32,
        hc_count: usize,
        out_hc_f32: &mut [f32],
    ) -> Result<()> {
        if hc_count == 0 {
            return Err(FormatError::Contract(
                "lookup_one_hc_f32 requires hc_count > 0".into(),
            ));
        }
        let need = hc_count.checked_mul(self.hidden_size).ok_or_else(|| {
            FormatError::Contract("lookup_one_hc_f32 output length overflow".into())
        })?;
        if out_hc_f32.len() < need {
            return Err(FormatError::Contract(format!(
                "lookup_one_hc_f32 out_hc_f32 len {} < {need}",
                out_hc_f32.len()
            )));
        }
        self.lookup_f32(&[token_id], &mut out_hc_f32[..self.hidden_size])?;
        for s in 1..hc_count {
            let dst_start = s * self.hidden_size;
            out_hc_f32.copy_within(0..self.hidden_size, dst_start);
        }
        Ok(())
    }
}
