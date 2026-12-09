use super::*;

/// Exact IEEE-754 binary16 -> binary32 conversion (handles subnormals, zeros, infinities, NaNs).
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let frac = (h & 0x03FF) as u32;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let shift = frac.leading_zeros() - 21;
        let e32 = (127 - 14 - shift) << 23;
        let m32 = ((frac << shift) & 0x03FF) << 13;
        f32::from_bits(sign | e32 | m32)
    } else if exp == 31 {
        if frac == 0 {
            f32::from_bits(sign | 0x7F80_0000)
        } else {
            f32::from_bits(sign | 0x7FC0_0000 | (frac << 13))
        }
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13))
    }
}

/// Exact IEEE-754 binary32 -> binary16 conversion (round-to-nearest-even, handles subnormals).
#[inline]
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;
    if exp == 255 {
        return if frac == 0 {
            sign | 0x7C00
        } else {
            sign | 0x7E00 | ((frac >> 13) as u16)
        };
    }
    let e = exp - 112;
    if e >= 31 {
        return sign | 0x7C00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = frac | 0x0080_0000;
        let sh = (14 - e) as u32;
        let half = 1u32 << (sh - 1);
        let rem = m & ((1u32 << sh) - 1);
        let q = m >> sh;
        let round = u32::from(rem > half || (rem == half && (q & 1) != 0));
        return sign | ((q + round) as u16);
    }
    let rem = frac & 0x1FFF;
    let q = frac >> 13;
    let round = u32::from(rem > 0x1000 || (rem == 0x1000 && (q & 1) != 0));
    let out = ((e as u32) << 10) + q + round;
    if out >= 0x7C00 {
        sign | 0x7C00
    } else {
        sign | (out as u16)
    }
}

#[inline]
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Decode one 16-bit codeword window under `trellis-w15` at rate `rate_n` -> f16 bits.
#[inline]
pub fn decode_hash_mask_w15(cw: u16, mult: u32, mask: u32) -> u16 {
    let cw_masked = (cw as u32) & WINDOW_MASK;
    let p = cw_masked.wrapping_mul(mult) & mask;
    let sum = f32_to_f16(f16_to_f32((p & 0xFFFF) as u16) + f16_to_f32((p >> 16) as u16));
    f32_to_f16(f16_to_f32(sum) * 4096.0f32)
}

/// Full 65536-entry f16-bit LUT for `trellis-w15` at rate `rate_n`.
pub fn trellis_lut(rate_n: usize) -> Vec<u16> {
    assert_trellis_w15_digest();
    let (mult, mask) = trellis_w15_pair(rate_n).unwrap_or_else(|| {
        panic!("invalid trellis-w15 rate n={rate_n} (expected even in 16..=128)")
    });
    (0..65536u32)
        .map(|cw| decode_hash_mask_w15(cw as u16, mult, mask))
        .collect()
}

/// Unpack one `16x16` STQ trellis tile (`tile_hw.len() == rate_n`) -> 256 f16 bits in `[r * 16 + c]` order.
/// Exact match to `stqref.py::tiles_inner` (tail-biting MSB-first stream + `TENSOR_CORE_PERM`).
pub fn unpack_tile(tile_hw: &[u16], rate_n: usize, lut: &[u16]) -> [u16; 256] {
    debug_assert_eq!(tile_hw.len(), rate_n);
    debug_assert_eq!(lut.len(), 65536);
    let wc = rate_n / 2;
    let tot = 16 * rate_n;
    let mut words = [0u64; 64]; // max wc = 128/2 = 64
    for i in 0..wc {
        words[i] = (tile_hw[2 * i] as u64) | ((tile_hw[2 * i + 1] as u64) << 16);
    }
    let mut tile = [0u16; 256];
    for t in 0..256usize {
        let e = ((t + 1) * rate_n) >> 4;
        let end = e + tot;
        let start = end - 16;
        let i0 = start / 32;
        let i1 = (end - 1) / 32;
        let sh = (i1 + 1) * 32 - end;
        let merged = (words[i0 % wc] << 32) | words[i1 % wc];
        let cw = ((merged >> sh) & 0xFFFF) as usize;
        tile[TENSOR_CORE_PERM[t] as usize] = lut[cw];
    }
    tile
}

/// Unpack all `[in_tiles, out_tiles, rate_n]` tiles -> `[in_tiles * 16, out_tiles * 16]` f16 bits (row = input).
pub fn tiles_inner(tr: &[u16], in_tiles: usize, out_tiles: usize, rate_n: usize) -> Vec<u16> {
    assert_eq!(
        tr.len(),
        in_tiles * out_tiles * rate_n,
        "trellis length mismatch"
    );
    let lut = trellis_lut(rate_n);
    let in_dim = in_tiles * 16;
    let out_dim = out_tiles * 16;
    let mut out = vec![0u16; in_dim * out_dim];
    for it in 0..in_tiles {
        for ot in 0..out_tiles {
            let base = (it * out_tiles + ot) * rate_n;
            let tile = unpack_tile(&tr[base..base + rate_n], rate_n, &lut);
            for r in 0..16 {
                let dst = (it * 16 + r) * out_dim + ot * 16;
                out[dst..dst + 16].copy_from_slice(&tile[r * 16..(r + 1) * 16]);
            }
        }
    }
    out
}

/// In-place normalized 128-point Walsh-Hadamard transform (`H_128 / sqrt(128)`) on each 128-element block (f64).
pub fn h128_inplace_f64(v: &mut [f64]) {
    assert_eq!(
        v.len() % 128,
        0,
        "h128_inplace_f64 requires multiple of 128, got {}",
        v.len()
    );
    let scale = 1.0f64 / 128.0f64.sqrt();
    for blk in v.chunks_exact_mut(128) {
        let mut h = 1usize;
        while h < 128 {
            let step = h * 2;
            let mut i = 0;
            while i < 128 {
                for j in i..i + h {
                    let a = blk[j];
                    let b = blk[j + h];
                    blk[j] = a + b;
                    blk[j + h] = a - b;
                }
                i += step;
            }
            h = step;
        }
        for x in blk.iter_mut() {
            *x *= scale;
        }
    }
}

/// Out-of-place block-diagonal normalized H128 transform (f64).
pub fn h128_f64(x: &[f64]) -> Vec<f64> {
    let mut v = x.to_vec();
    h128_inplace_f64(&mut v);
    v
}

/// In-place normalized 128-point Walsh-Hadamard transform (`H_128 / sqrt(128)`) on each 128-element block (f32).
pub fn h128_inplace_f32(v: &mut [f32]) {
    assert_eq!(
        v.len() % 128,
        0,
        "h128_inplace_f32 requires multiple of 128, got {}",
        v.len()
    );
    let scale = 1.0f32 / 128.0f32.sqrt();
    for blk in v.chunks_exact_mut(128) {
        let mut h = 1usize;
        while h < 128 {
            let step = h * 2;
            let mut i = 0;
            while i < 128 {
                for j in i..i + h {
                    let a = blk[j];
                    let b = blk[j + h];
                    blk[j] = a + b;
                    blk[j + h] = a - b;
                }
                i += step;
            }
            h = step;
        }
        for x in blk.iter_mut() {
            *x *= scale;
        }
    }
}

/// Out-of-place block-diagonal normalized H128 transform (f32).
pub fn h128_f32(x: &[f32]) -> Vec<f32> {
    let mut v = x.to_vec();
    h128_inplace_f32(&mut v);
    v
}

/// Reconstruct full public weight `W [IN, OUT]` (`y = x @ W`) in f64, matching `stqref.py::dense`.
/// Also supports any 128-aligned tile block (`in_tiles % 8 == 0`, `out_tiles % 8 == 0`, e.g., 128-row `lm_head` slice).
pub fn dense_decode_f64(
    tr: &[u16],
    suh: &[u16],
    svh: &[u16],
    in_tiles: usize,
    out_tiles: usize,
    rate_n: usize,
) -> Vec<f64> {
    let in_dim = in_tiles * 16;
    let out_dim = out_tiles * 16;
    assert!(
        in_dim % 128 == 0 && out_dim % 128 == 0,
        "IN={in_dim}, OUT={out_dim} must be multiples of 128"
    );
    assert_eq!(suh.len(), in_dim, "suh length mismatch");
    assert_eq!(svh.len(), out_dim, "svh length mismatch");

    let inner = tiles_inner(tr, in_tiles, out_tiles, rate_n);
    let mut w: Vec<f64> = inner.iter().map(|&bits| f16_to_f32(bits) as f64).collect();

    // Input-side H128 on each 128-row block of every column, then * suh[i].
    let mut col = [0.0f64; 128];
    for bi in 0..(in_dim / 128) {
        let r0 = bi * 128;
        for o in 0..out_dim {
            for k in 0..128 {
                col[k] = w[(r0 + k) * out_dim + o];
            }
            h128_inplace_f64(&mut col);
            for k in 0..128 {
                w[(r0 + k) * out_dim + o] = col[k];
            }
        }
    }
    for i in 0..in_dim {
        let s = f16_to_f32(suh[i]) as f64;
        let row = &mut w[i * out_dim..(i + 1) * out_dim];
        for v in row.iter_mut() {
            *v *= s;
        }
    }
    // Output-side H128 on each 128-col block of every row, then * svh[o].
    let sv: Vec<f64> = svh.iter().map(|&b| f16_to_f32(b) as f64).collect();
    for i in 0..in_dim {
        let row = &mut w[i * out_dim..(i + 1) * out_dim];
        h128_inplace_f64(row);
        for (v, &s) in row.iter_mut().zip(&sv) {
            *v *= s;
        }
    }
    w
}

/// Reconstruct public weight `W [IN, OUT]` (`y = x @ W`) in f32.
pub fn dense_decode_f32(
    tr: &[u16],
    suh: &[u16],
    svh: &[u16],
    in_tiles: usize,
    out_tiles: usize,
    rate_n: usize,
) -> Vec<f32> {
    let in_dim = in_tiles * 16;
    let out_dim = out_tiles * 16;
    assert!(
        in_dim % 128 == 0 && out_dim % 128 == 0,
        "IN={in_dim}, OUT={out_dim} must be multiples of 128"
    );
    assert_eq!(suh.len(), in_dim, "suh length mismatch");
    assert_eq!(svh.len(), out_dim, "svh length mismatch");

    let inner = tiles_inner(tr, in_tiles, out_tiles, rate_n);
    let mut w: Vec<f32> = inner.iter().map(|&bits| f16_to_f32(bits)).collect();

    let mut col = [0.0f32; 128];
    for bi in 0..(in_dim / 128) {
        let r0 = bi * 128;
        for o in 0..out_dim {
            for k in 0..128 {
                col[k] = w[(r0 + k) * out_dim + o];
            }
            h128_inplace_f32(&mut col);
            for k in 0..128 {
                w[(r0 + k) * out_dim + o] = col[k];
            }
        }
    }
    for i in 0..in_dim {
        let s = f16_to_f32(suh[i]);
        let row = &mut w[i * out_dim..(i + 1) * out_dim];
        for v in row.iter_mut() {
            *v *= s;
        }
    }
    let sv: Vec<f32> = svh.iter().map(|&b| f16_to_f32(b)).collect();
    for i in 0..in_dim {
        let row = &mut w[i * out_dim..(i + 1) * out_dim];
        h128_inplace_f32(row);
        for (v, &s) in row.iter_mut().zip(&sv) {
            *v *= s;
        }
    }
    w
}

/// Exact match to `stqref.py::project_f64`:
/// `t = f16?(H128(f16?(x) * suh)); inner = f16?(t @ W_inner); y = f16?(H128(inner) * svh)`.
///
/// Precision contracts:
/// - `project_f64(..., round16 = true)`: matches `stqref.py(round16=True)` bit-for-bit (FP16 rounding at
///   input, post-H128 `t`, pre-output-H128 `inner`, and final scaled output). Use for Python cross-checks only.
/// - `project_f64(..., round16 = false)`: pure FP64 reference (no FP16 rounding at any stage).
/// - `project_f64_kernel_ref(...)`: exact Metal 3.2 kernel precision contract (`k_stq_h128_pre` / `k_stq_k6_mma_m*` /
///   `k_stq_egu_rag` / `k_stq_edn_rag`): FP32 `x * suh -> H128 -> half(x_prep)` (the single FP16 staging step),
///   then FP32-equivalent accumulation through inner matmul, output H128, and `svh` scaling (zero FP16 truncation
///   on `inner` or final output). Use for Gate-0 GPU kernel parity in `stqchk`.
pub fn project_f64(
    x: &[f32],
    tr: &[u16],
    suh: &[u16],
    svh: &[u16],
    in_tiles: usize,
    out_tiles: usize,
    rate_n: usize,
    round16: bool,
) -> Vec<f64> {
    let in_dim = in_tiles * 16;
    let out_dim = out_tiles * 16;
    assert_eq!(x.len(), in_dim, "input x length mismatch");
    assert_eq!(suh.len(), in_dim, "suh length mismatch");
    assert_eq!(svh.len(), out_dim, "svh length mismatch");

    let mut t: Vec<f64> = x
        .iter()
        .zip(suh.iter())
        .map(|(&xi, &su)| {
            let xf = if round16 {
                f16_to_f32(f32_to_f16(xi))
            } else {
                xi
            };
            (xf as f64) * (f16_to_f32(su) as f64)
        })
        .collect();
    h128_inplace_f64(&mut t);
    if round16 {
        for v in &mut t {
            *v = f16_to_f32(f32_to_f16(*v as f32)) as f64;
        }
    }

    let w_inner = tiles_inner(tr, in_tiles, out_tiles, rate_n);
    let mut inner = vec![0.0f64; out_dim];
    for i in 0..in_dim {
        let ti = t[i];
        let row = &w_inner[i * out_dim..(i + 1) * out_dim];
        for o in 0..out_dim {
            inner[o] += ti * (f16_to_f32(row[o]) as f64);
        }
    }
    if round16 {
        for v in &mut inner {
            *v = f16_to_f32(f32_to_f16(*v as f32)) as f64;
        }
    }

    h128_inplace_f64(&mut inner);
    for (v, &sv) in inner.iter_mut().zip(svh.iter()) {
        *v *= f16_to_f32(sv) as f64;
        if round16 {
            *v = f16_to_f32(f32_to_f16(*v as f32)) as f64;
        }
    }
    inner
}

/// High-precision reference for `stqchk`: applies FP16 `x_prep` (matching `k_stq_h128_pre`) then accumulates
/// inner product, output `H128`, and `svh` scaling in FP64 (bounding Metal FP32 rounding within `< 5e-4` rel err).
pub fn project_f64_kernel_ref(
    x: &[f32],
    tr: &[u16],
    suh: &[u16],
    svh: &[u16],
    in_tiles: usize,
    out_tiles: usize,
    rate_n: usize,
) -> Vec<f64> {
    let in_dim = in_tiles * 16;
    let out_dim = out_tiles * 16;
    assert_eq!(x.len(), in_dim, "input x length mismatch");
    assert_eq!(suh.len(), in_dim, "suh length mismatch");
    assert_eq!(svh.len(), out_dim, "svh length mismatch");

    let mut t: Vec<f32> = x
        .iter()
        .zip(suh.iter())
        .map(|(&xi, &su)| xi * f16_to_f32(su))
        .collect();
    h128_inplace_f32(&mut t);
    let t16: Vec<f64> = t
        .iter()
        .map(|&v| f16_to_f32(f32_to_f16(v)) as f64)
        .collect();

    let w_inner = tiles_inner(tr, in_tiles, out_tiles, rate_n);
    let mut inner = vec![0.0f64; out_dim];
    for i in 0..in_dim {
        let ti = t16[i];
        let row = &w_inner[i * out_dim..(i + 1) * out_dim];
        for o in 0..out_dim {
            inner[o] += ti * (f16_to_f32(row[o]) as f64);
        }
    }
    h128_inplace_f64(&mut inner);
    for (v, &sv) in inner.iter_mut().zip(svh.iter()) {
        *v *= f16_to_f32(sv) as f64;
    }
    inner
}
