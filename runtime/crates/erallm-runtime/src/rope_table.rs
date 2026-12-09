//! Precomputed FP32 rotary cosine/sine tables (default 1M RoPE and YaRN).

use crate::{Result, RopeConfig, RuntimeError};

/// Precomputed FP32 rotary cosine/sine tables (`[max_seq, rot_dim / 2]`) supporting both default
/// 1M RoPE (`mscale = 1.0`) and YaRN (`mscale` + frequency correction ramp).
#[derive(Clone, Debug, PartialEq)]
pub struct RopeTable {
    max_seq: usize,
    rot_dim: usize,
    half_dim: usize,
    mscale: f64,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl RopeTable {
    /// Build contiguous `[max_seq, rot_dim / 2]` FP32 cos/sin tables from `rope`.
    ///
    /// For YaRN (`rope.is_yarn()`), each entry is premultiplied by `rope.mscale()`, matching
    /// Metal `qsa.rs` (`cos(a) * ROPE_MSCALE`, `sin(a) * ROPE_MSCALE`) and CUDA `cuda_engine_load.cu`.
    pub fn build(rope: &RopeConfig, max_seq: usize) -> Result<Self> {
        let rot_dim = rope.rot_dim();
        if max_seq == 0 {
            return Err(RuntimeError::InvalidInput(
                "RopeTable::build requires max_seq > 0".into(),
            ));
        }
        if rot_dim == 0 || !rot_dim.is_multiple_of(2) {
            return Err(RuntimeError::Config(format!(
                "RopeTable::build requires positive even rot_dim, got {rot_dim}"
            )));
        }
        let half_dim = rot_dim / 2;
        let inv_freq = rope.inv_freq();
        if inv_freq.len() != half_dim {
            return Err(RuntimeError::Config(format!(
                "inv_freq len {} != rot_dim / 2 ({half_dim})",
                inv_freq.len()
            )));
        }
        let mscale = rope.mscale();
        let total = max_seq
            .checked_mul(half_dim)
            .ok_or_else(|| RuntimeError::Config("RopeTable size overflow".into()))?;
        let mut cos = vec![0.0f32; total];
        let mut sin = vec![0.0f32; total];
        for pos in 0..max_seq {
            let p_f = pos as f64;
            let row = pos * half_dim;
            for (i, &freq) in inv_freq.iter().enumerate() {
                let ang = p_f * freq;
                cos[row + i] = (ang.cos() * mscale) as f32;
                sin[row + i] = (ang.sin() * mscale) as f32;
            }
        }
        Ok(Self {
            max_seq,
            rot_dim,
            half_dim,
            mscale,
            cos,
            sin,
        })
    }

    /// Number of precomputed sequence positions.
    #[inline]
    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    /// Rotary dimension per head (`2 * half_dim`).
    #[inline]
    pub fn rot_dim(&self) -> usize {
        self.rot_dim
    }

    /// Half rotary dimension (`cos`/`sin` columns per position).
    #[inline]
    pub fn half_dim(&self) -> usize {
        self.half_dim
    }

    /// Effective attention scale multiplier (`1.0` for default RoPE, `> 1.0` for YaRN).
    #[inline]
    pub fn mscale(&self) -> f64 {
        self.mscale
    }

    /// Flat `[max_seq * half_dim]` cosine table.
    #[inline]
    pub fn cos(&self) -> &[f32] {
        &self.cos
    }

    /// Flat `[max_seq * half_dim]` sine table.
    #[inline]
    pub fn sin(&self) -> &[f32] {
        &self.sin
    }

    /// Borrow the cosine slice `[half_dim]` at sequence position `pos`.
    pub fn cos_row(&self, pos: usize) -> Option<&[f32]> {
        (pos < self.max_seq).then(|| &self.cos[pos * self.half_dim..(pos + 1) * self.half_dim])
    }

    /// Borrow the sine slice `[half_dim]` at sequence position `pos`.
    pub fn sin_row(&self, pos: usize) -> Option<&[f32]> {
        (pos < self.max_seq).then(|| &self.sin[pos * self.half_dim..(pos + 1) * self.half_dim])
    }
}
