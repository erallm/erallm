//! lmh38: exact greedy lm_head argmax for Qwen3.8-Flash-Next (`language_model.lm_head`, MLX affine 8-bit g64,
//! V = 248320 rows, D = 2560) on Apple GPUs (Metal), by bound-and-prune. Generalizes `llm/gpulmh` (Q8_0, 0.5B).
//!
//! The result EQUALS the argmax (ties -> lowest row) of the dense affine GEMV whose per-row arithmetic is `affrow`
//! in the MSL below, which is the arithmetic of the tuned `metalkern::affine` A8 body used by q38c (lane l owns the
//! 16-byte chunks l, l+32, ..; d = 4-way float4 fma chain; a = fma(s, d, fma(b, sum x, a)); simd_sum), so the logits are
//! bit-identical to q38c's lm_head GEMV. The pruning bound is rigorous and includes all floating-point error;
//! calibration (data/lmh38_calib.bin) only affects speed, never the result.
//!
//! Math (row r, x = lm_head input, A = f16 rotation ~ PCA basis^T, B = A^-1 in f64):
//!   <W_r, x> = <Y_r, A x> + <e_r, x>,  Y_r = B^T W_r (f64),  ||e_r|| <= c (checked at build)
//!   P = fl(A x) = A x + delta,  |delta_j| <= g96 * sum_i |A_ji||x_i|      (k_rot)
//!   Y_r = C0_r + C1_r + C2_r + C3_r + U3_r  (stage k codes the residual of stage k-1; 0/4/8 bits per coordinate)
//!   est_k = fl(sum_{i<=k} <Ci_r, P>),  |<Uk_r, P>| <= n_k[r] X_k,  n_k = sqrt(sum Uk^2 / w_k), X_k = sqrt(sum P^2 w_k)
//!   ub_k = est_k + n_k X_k + E_k + G + 1e-5 (|est_k| + |est_0|) + 1e-4  >=  ref_r  (the GPU dense logit)
//!     E_k: fp error of est_k;  G = ymax ||delta|| + (amax g32 + c) ||x||  (rotation, inversion, reference fp error)
//!   A row with ub_k < L, L = the reference logit of any row, cannot be the argmax, not even a tie.
//! Pipeline (5 dispatches, fixed grids, no CPU sync):
//!   k_rot  (80 TGs)  P = A x, scaled P per stage, per-token partial sums; resets L and the stats of this call
//!   k_tok  (1 TG)    per-token constants (K, X, error terms), per-lane digit multipliers of all stages
//!   k_s0   (NTG0)    stage 0 (512 B/row, streamed) for every row -> e0[]; each TG raises L with the exact logit of its
//!                    best estimate
//!   k_s1x  (NTGR)    streamed over rows: ub0 = e0 + n0 X0 >= L ? stage 1, 2, 3 (256 B records of the survivors) and
//!                    the exact affine logit of the last survivors; best (logit, row) per TG
//!   k_final (1 TG)   argmax over TGs, ties -> lowest row
use metal::*;
use std::sync::atomic::{AtomicUsize, Ordering};

pub mod st;

pub const V: usize = 248320;
pub const D: usize = 2560;
pub const GS: usize = 64;
pub const NG: usize = D / GS;
/// bytes of one dense row (q + packed scale|bias)
pub const ROWB: usize = D + 4 * NG;
const RB: usize = 8;
pub const VP: usize = (V + 511) / 512 * 512;
const NROT: usize = D / 32;
pub const NST: usize = 4;
/// 4-bit digit slots: stage 0 1024 (128 words, lane l: slots 32l..32l+31); stages 1..3 512 (63 words + n_k in word 63,
/// lane l: slots 16l..16l+15). mult/dmap layout: stage 0 at 0, stage k>=1 at SL0 + (k-1) SLR.
const SL0: usize = 1024;
const SLR: usize = 512;
const MSLOT: usize = SL0 + (NST - 1) * SLR;
const fn sbase(k: usize) -> usize {
    if k == 0 {
        0
    } else {
        SL0 + (k - 1) * SLR
    }
}
const NTG0: usize = 240;
const NTGR: usize = 240;
const NTGD: usize = 640;

mod msl;
mod runtime;
use msl::MSL;

pub fn h2f(h: u16) -> f32 {
    let s = ((h as u32) & 0x8000) << 16;
    let e = ((h >> 10) & 31) as i32;
    let m = (h & 1023) as u32;
    if e == 0 {
        let v = m as f32 / 16777216.0;
        return if s != 0 { -v } else { v };
    }
    if e == 31 {
        return f32::from_bits(s | 0x7f80_0000 | (m << 13));
    }
    f32::from_bits(s | (((e - 15 + 127) as u32) << 23) | (m << 13))
}
/// round a non-negative f64 up to an f32 that is >= it
fn up32(v: f64) -> f32 {
    let f = v as f32;
    if (f as f64) < v {
        f32::from_bits(f.to_bits() + 1)
    } else {
        f
    }
}
pub fn bf(u: u16) -> f32 {
    f32::from_bits((u as u32) << 16)
}

pub fn par_chunks(n: usize, chunk: usize, f: impl Fn(usize, usize) + Sync) {
    let next = AtomicUsize::new(0);
    let nt = std::thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(8)
        .min(16);
    std::thread::scope(|s| {
        for _ in 0..nt {
            s.spawn(|| loop {
                let c = next.fetch_add(1, Ordering::Relaxed);
                let r0 = c * chunk;
                if r0 >= n {
                    break;
                }
                f(r0, (r0 + chunk).min(n));
            });
        }
    });
}

#[link(name = "Accelerate", kind = "framework")]
extern "C" {
    fn cblas_dgemm(
        order: i32,
        ta: i32,
        tb: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f64,
        a: *const f64,
        lda: i32,
        b: *const f64,
        ldb: i32,
        beta: f64,
        c: *mut f64,
        ldc: i32,
    );
}
/// row-major C[m,n] = A[m,k] B[k,n] in f64 (Accelerate)
pub fn dgemm(m: usize, k: usize, n: usize, a: &[f64], b: &[f64], c: &mut [f64]) {
    assert!(a.len() >= m * k && b.len() >= k * n && c.len() >= m * n);
    unsafe {
        cblas_dgemm(
            101,
            111,
            111,
            m as i32,
            n as i32,
            k as i32,
            1.0,
            a.as_ptr(),
            k as i32,
            b.as_ptr(),
            n as i32,
            0.0,
            c.as_mut_ptr(),
            n as i32,
        )
    }
}

pub struct Stage {
    pub bits: Vec<u8>,
    pub s: Vec<f32>,
    pub w: Vec<f32>,
}
pub struct Calib {
    pub a16: Vec<u16>,
    pub st: Vec<Stage>,
    pub perm: Vec<u32>,
}
pub fn parse_calib(b: &[u8]) -> Calib {
    let u32at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    assert!(
        &b[0..4] == b"LM38"
            && u32at(4) == 1
            && u32at(8) as usize == D
            && u32at(12) as usize == V
            && u32at(16) as usize == NST,
        "bad lmh38 calib"
    );
    let mut o = 20;
    let a16: Vec<u16> = b[o..o + 2 * D * D]
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    o += 2 * D * D;
    let f32s = |o: usize| -> Vec<f32> {
        b[o..o + 4 * D]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    };
    let mut st = vec![];
    for k in 0..NST {
        let bits = b[o..o + D].to_vec();
        o += D;
        let s = f32s(o);
        o += 4 * D;
        let w = f32s(o);
        o += 4 * D;
        assert!(
            bits.iter().all(|&v| matches!(v, 0 | 4 | 8))
                && w.iter().all(|&v| v > 0.0 && v.is_finite())
                && s.iter().all(|&v| v > 0.0 && v.is_finite())
        );
        let nb: usize = bits.iter().map(|&v| v as usize).sum();
        assert!(
            nb <= if k == 0 { 4 * SL0 } else { 4 * (SLR - 8) },
            "stage {k}: {nb} bits"
        );
        st.push(Stage { bits, s, w });
    }
    let perm: Vec<u32> = b[o..o + 4 * V]
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let mut seen = vec![false; V];
    for &p in &perm {
        assert!(!seen[p as usize]);
        seen[p as usize] = true
    }
    Calib { a16, st, perm }
}

/// The lm_head weights in q38c's packed layout: `qs` = MLX bytes [V][2560] (8-bit: unchanged), `sb` = one u32 per
/// (row, group) = scale_bf16 | bias_bf16 << 16, [V][40] (`q38c::layout::pack`, `metalkern::affine::pack`).
pub struct Weights<'a> {
    pub qs: &'a [u8],
    pub sb: &'a [u32],
}

/// Exact greedy lm_head on the GPU. Scratch buffers are per instance: encode calls of one instance must execute in
/// encode order (serial compute encoder, or successive encoders).
pub struct Lmh38 {
    p_rot: ComputePipelineState,
    p_tok: ComputePipelineState,
    p_s0: ComputePipelineState,
    p_s1x: ComputePipelineState,
    p_fin: ComputePipelineState,
    p_dense: ComputePipelineState,
    p_logits: ComputePipelineState,
    a: Buffer,
    stg: Buffer,
    dmap: Buffer,
    pl0: Buffer,
    n0: Buffer,
    plr: Buffer,
    pub qs: Buffer,
    pub sb: Buffer,
    orig: Buffer,
    cfg: Buffer,
    ps: Buffer,
    partial: Buffer,
    st: Buffer,
    part: Buffer,
    e0: Buffer,
    tokc: Buffer,
    mult: Buffer,
    pub info: String,
}

fn buf<T>(dev: &DeviceRef, v: &[T]) -> Buffer {
    dev.new_buffer_with_data(
        v.as_ptr() as *const _,
        (std::mem::size_of_val(v)).max(16) as u64,
        MTLResourceOptions::StorageModeShared,
    )
}
fn zbuf(dev: &DeviceRef, bytes: usize) -> Buffer {
    dev.new_buffer(bytes.max(16) as u64, MTLResourceOptions::StorageModeShared)
}
struct SyncPtr<T>(*mut T);
unsafe impl<T> Sync for SyncPtr<T> {}
unsafe impl<T> Send for SyncPtr<T> {}
impl<T> SyncPtr<T> {
    unsafe fn at(&self, i: usize) -> *mut T {
        self.0.add(i)
    }
}

/// f64 dequantized row r (w = s q + b)
pub fn row_f64(w: &Weights, r: usize, out: &mut [f64]) {
    for g in 0..NG {
        let v = w.sb[r * NG + g];
        let (s, b) = (bf(v as u16) as f64, bf((v >> 16) as u16) as f64);
        for i in 0..GS {
            out[g * GS + i] = s * w.qs[r * D + g * GS + i] as f64 + b
        }
    }
}
