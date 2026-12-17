#![allow(dead_code)] // Pure-CPU STQ reference decoder & schema helpers.
//! Pure-CPU trellis-w15 STQ reference decoder and native v1 Manifest/safetensors/RoPE schema loader.
//! Strictly 0-GPU: zero Metal types, zero device calls, no full-shard weight loads into RAM.

use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::Read;
use std::os::unix::fs::FileExt;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};

pub use erallm_assets::trellis::{
    codebook_digest, trellis_w15_pair, TENSOR_CORE_PERM, TRELLIS_W15, TRELLIS_W15_DIGEST,
    TRELLIS_W15_N_HI, TRELLIS_W15_N_LO, WINDOW, WINDOW_MASK,
};
pub const NUM_EXPERTS: usize = 512;
pub const BF16_NGRAM_DIM: usize = 160;
pub const BF16_NGRAM_ROW_BYTES: usize = BF16_NGRAM_DIM * 2; // 320 B

/// Verify a trellis-w15 `(mult, mask)` table against an expected 8-hex digest.
pub fn verify_trellis_w15_table(rows: &[(u32, u32)], expected: &str) -> Result<String, String> {
    if rows.len() != 57 {
        return Err(format!("trellis-w15 table length {} != 57", rows.len()));
    }
    let got = codebook_digest(rows, TRELLIS_W15_N_LO);
    if got != expected {
        return Err(format!(
            "trellis-w15 codebook digest mismatch: got {got}, expected {expected}"
        ));
    }
    Ok(got)
}

/// Assert compiled-in `TRELLIS_W15` table matches pinned digest `"37f72431"` (panics on any mismatch).
pub fn assert_trellis_w15_digest() {
    verify_trellis_w15_table(&TRELLIS_W15, TRELLIS_W15_DIGEST).unwrap_or_else(|e| panic!("{e}"));
}

mod decode;
mod meta;
mod moe_plan;
mod rope;
mod schema;
#[cfg(test)]
mod tests_core;
#[cfg(test)]
mod tests_schema;

pub use decode::*;
pub use meta::*;
pub use moe_plan::{moe_layer_plan_from_store, moe_layer_plan_from_store_cfg};
pub use rope::*;
pub use schema::{
    expected_dense_stq_kn, expected_dense_stq_kn_cfg, is_supported_stq_rate,
    validate_dense_stq_tensor, StqModelSchema, MOE_DN_IN_TILES, MOE_DN_OUT_TILES, MOE_GU_IN_TILES,
    MOE_GU_OUT_TILES, STQ_SUPPORTED_RATES,
};

use meta::{align256, read_u16_at};
#[cfg(test)]
use moe_plan::build_moe_layer_plan;
use moe_plan::build_moe_layer_plan_cfg;
#[cfg(test)]
use schema::scan_safetensors_header_files;
use schema::{scan_safetensors_headers, HeaderTensor};
