#![allow(dead_code)] // PR-0 pure-CPU STQ reference & schema; PR-1 wires Metal kernels and runtime loaders.
//! Pure-CPU trellis-w15 STQ reference decoder and native v1 Manifest/safetensors/RoPE schema loader.
//! Strictly 0-GPU: zero Metal types, zero device calls, no full-shard weight loads into RAM.

use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::Read;
use std::os::unix::fs::FileExt;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};

/// TRELLIS window width (bits). All Sushi STQ / arm3b checkpoints use `WINDOW = 15` (`0x7FFF` mask).
pub const WINDOW: u32 = 15;
pub const WINDOW_MASK: u32 = (1u32 << WINDOW) - 1;
pub const TRELLIS_W15_N_LO: usize = 16;
pub const TRELLIS_W15_N_HI: usize = 128;
pub const TRELLIS_W15_DIGEST: &str = "37f72431";
pub const NUM_EXPERTS: usize = 512;
pub const BF16_NGRAM_DIM: usize = 160;
pub const BF16_NGRAM_ROW_BYTES: usize = BF16_NGRAM_DIM * 2; // 320 B

/// Exact 57-row `(mult, mask)` codebook table for `trellis-w15`, even `n = 16..=128` (`K1..K8`).
/// Matches `stqref.py` and `sushi src/exl3/codebook_tables.zig` (SHA-256 prefix `"37f72431"`).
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

/// Minimal FIPS 180-4 SHA-256 (zero external crate dependency).
fn sha256(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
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
    for chunk in padded.chunks_exact(64) {
        for i in 0..16 {
            w[i] = u32::from_be_bytes(chunk[4 * i..4 * i + 4].try_into().unwrap());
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
                .wrapping_add(K[i])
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

/// First 8 lowercase hex digits of SHA-256 over `<n>,<mult:08x>,<mask:08x>\n` for ascending even `n` from `n_lo`.
/// Matches `sushi src/exl3/codebook_tables.zig::digestOf`.
pub fn codebook_digest(rows: &[(u32, u32)], n_lo: usize) -> String {
    let mut buf = String::with_capacity(rows.len() * 24);
    for (i, &(mult, mask)) in rows.iter().enumerate() {
        let n = n_lo + 2 * i;
        use std::fmt::Write;
        writeln!(&mut buf, "{n},{mult:08x},{mask:08x}").unwrap();
    }
    let hash = sha256(buf.as_bytes());
    format!(
        "{:02x}{:02x}{:02x}{:02x}",
        hash[0], hash[1], hash[2], hash[3]
    )
}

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

/// Lookup `(mult, mask)` for even rate `n in 16..=128`.
pub fn trellis_w15_pair(rate_n: usize) -> Option<(u32, u32)> {
    if rate_n < TRELLIS_W15_N_LO || rate_n > TRELLIS_W15_N_HI || rate_n % 2 != 0 {
        return None;
    }
    Some(TRELLIS_W15[(rate_n - TRELLIS_W15_N_LO) / 2])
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
