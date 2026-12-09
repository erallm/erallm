//! Shared host-RAM asset engine for discrete-VRAM (CUDA / Vulkan / ROCm) and CPU adapters:
//! - [`PleHostEngine`] + [`PleSequenceHasher`]: 32K-entry unit-RMS LUT + `rayon` parallel O(1) `Q4PLES1\0` decoder
//! - [`EmbedHostTable`]: unified host-RAM BF16 / affine-8b / affine-4b embedding lookup

mod embed;
mod ple_decoder;

pub use embed::EmbedHostTable;
pub use ple_decoder::{
    build_trellis_w15_unit_lut, PleHostEngine, PleSequenceHasher, DEFAULT_PLE_HEAD_OFFSETS,
    DEFAULT_PLE_HEAD_SIZES, DEFAULT_PLE_MULTS,
};
