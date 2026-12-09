//! 0-GPU tests for ADR-0003 Metal Wave 6E-2: the `stq_w6e_tile<N>` fast lane decoders (every lane / codeword slot vs
//! `stq_lane_read<N>` + `stq_word_at`, random and edge trellis words), the `MTILE = 64` / 256-thread
//! `k_stq_k6_smat_w6d` grid and layout, and the column-major `k_moe_write_w6` grid, coverage, and CPU model.

use super::msl_wave6d_smat::*;
use super::msl_wave6e::*;
use super::tests_core::{cpu_lane_read, cpu_word_at};
use super::*;
use crate::stq::{trellis_lut, unpack_tile, TENSOR_CORE_PERM};

fn body<'s>(src: &'s str, head: &str) -> &'s str {
    let b = &src[src.find(head).unwrap_or_else(|| panic!("{head}"))..];
    &b[..b.find("\n}\n").unwrap() + 2]
}

fn rng(seed: u64) -> impl FnMut() -> u32 {
    let mut st = seed;
    move || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        st as u32
    }
}

/// CPU mirror of MSL `stq_w6e_funnel` (no `s == 0` select).
fn cpu_w6e_funnel(late: u32, early: u32, s: u32) -> u32 {
    (late >> s) | ((early << 1) << (31 - s))
}

/// CPU mirror of MSL `stq_lane_read_k6_bl`.
fn cpu_k6_bl(words: &[u32], g: u32) -> (u32, u32) {
    let last = (48 * (g + 1) - 1) >> 5;
    let prev = if last == 0 { 47 } else { last - 1 };
    let third = if prev == 0 { 47 } else { prev - 1 };
    let (a, b, c) = (
        words[last as usize],
        words[prev as usize],
        words[third as usize],
    );
    let s = ((g & 1) ^ 1) << 4;
    let lo = if s != 0 { (a >> 16) | (b << 16) } else { a };
    let hi = if s != 0 { (b >> 16) | (c << 16) } else { b };
    (lo, hi)
}

/// CPU mirror of MSL `stq_w6e_tile<N>`: the 8 raw codeword windows `stq_w6e_pick<stq_lane_sh(N, j)>(x, y, hi)`.
fn cpu_w6e_cw8(words: &[u32], n: u32, g: u32) -> [u32; 8] {
    let (x, y) = match n {
        64 => (words[g as usize], words[((g + 31) & 31) as usize]),
        96 => cpu_k6_bl(words, g),
        _ => {
            let w = n >> 1;
            let end = w * (g + 1);
            let last = (end - 1) >> 5;
            let prev = if last == 0 { w - 1 } else { last - 1 };
            let third = if prev == 0 { w - 1 } else { prev - 1 };
            let s = 0u32.wrapping_sub(end) & 31;
            let b = words[prev as usize];
            let x = cpu_w6e_funnel(words[last as usize], b, s);
            let y = if n == 48 {
                b >> s
            } else {
                cpu_w6e_funnel(b, words[third as usize], s)
            };
            (x, y)
        }
    };
    let hi = (x >> 16) | (y << 16);
    std::array::from_fn(|j| {
        let sh = (n >> 1) - (((j as u32 + 1) * n) >> 4);
        if sh <= 17 {
            x >> sh
        } else if sh >= 32 {
            y >> (sh - 32)
        } else {
            hi >> (sh - 16)
        }
    })
}

#[test]
fn wave6e_branchless_funnel_matches_reference_for_every_shift() {
    let mut next = rng(0xF00D);
    for _ in 0..4096 {
        let (late, early) = (next(), next());
        for s in 0..32u32 {
            let want = if s == 0 {
                late
            } else {
                (late >> s) | (early << (32 - s))
            };
            assert_eq!(cpu_w6e_funnel(late, early, s), want, "s={s}");
        }
    }
}

#[test]
fn wave6e_fast_readers_are_bit_exact_for_every_lane_and_slot() {
    assert_eq!(W6E_FAST_RATES, [48, 56, 64, 80, 96]);
    for n in W6E_FAST_RATES {
        let w = n / 2;
        let mut next = rng(0x9E37_79B9_7F4A_7C15 ^ n as u64);
        let mut tiles: Vec<Vec<u32>> = (0..2048)
            .map(|_| (0..w).map(|_| next()).collect())
            .collect();
        tiles.push(vec![0; w]);
        tiles.push(vec![u32::MAX; w]);
        tiles.push(
            (0..w as u32)
                .map(|i| 0xAAAA_5555u32.rotate_left(i))
                .collect(),
        );
        tiles.push((0..w as u32).map(|i| i.wrapping_mul(0x0101_0101)).collect());
        // One-hot words: any misrouted bit of any word shows up in some (g, j).
        for b in 0..(32 * w) {
            let mut t = vec![0u32; w];
            t[b / 32] = 1 << (b % 32);
            tiles.push(t);
        }
        let (mut diff15, mut diff16) = (0u32, 0u32);
        for words in &tiles {
            for g in 0..32u32 {
                let fast = cpu_w6e_cw8(words, n as u32, g);
                let bits = cpu_lane_read(words, n, g as usize);
                for (j, f) in fast.iter().enumerate() {
                    let sh = (w - (((j + 1) * n) >> 4)) as u32;
                    let r = cpu_word_at(bits, sh) as u32;
                    diff15 += ((f ^ r) & 0x7FFF).count_ones();
                    diff16 += ((f ^ r) & 0xFFFF).count_ones();
                }
            }
        }
        // The MSL decoder masks with 0x7FFF; for these rates the low 16 bits match as well.
        assert_eq!(
            diff15, 0,
            "N={n}: fast reader != stq_lane_read + stq_word_at"
        );
        assert_eq!(diff16, 0, "N={n}: low 16 bits differ");
        // Full-tile decode through the fast reader == `stq::unpack_tile`.
        let lut = trellis_lut(n);
        for words in tiles.iter().take(64) {
            let hw: Vec<u16> = words
                .iter()
                .flat_map(|x| [*x as u16, (*x >> 16) as u16])
                .collect();
            let want = unpack_tile(&hw, n, &lut);
            let mut got = [0u16; 256];
            for g in 0..32usize {
                let cw = cpu_w6e_cw8(words, n as u32, g as u32);
                for (j, c) in cw.iter().enumerate() {
                    got[TENSOR_CORE_PERM[g * 8 + j] as usize] = lut[(c & 0xFFFF) as usize];
                }
            }
            assert_eq!(got, want, "N={n}");
        }
    }
}

#[test]
fn wave6e_fast_reader_msl_mirrors_the_cpu_model() {
    let src = wave6d_smat_library_src(&ModelCfg::qwen4_35b());
    let f = body(&src, "static inline uint stq_w6e_funnel(");
    assert!(f.contains("return (late >> s) | ((early << 1u) << (31u - s));") && !f.contains('?'));
    let p = body(&src, "static inline uint stq_w6e_pick(");
    for frag in [
        "if (SH <= 17u) {",
        "return x >> (SH & 31u);",
        "} else if (SH >= 32u) {",
        "return y >> ((SH - 32u) & 31u);",
        "return hi >> ((SH - 16u) & 31u);",
    ] {
        assert!(p.contains(frag), "{frag}");
    }
    let t = body(&src, "static inline void stq_w6e_tile(");
    for frag in [
        "x = words[g];",
        "y = words[(g + 31u) & 31u];",
        "const uint2 bits = stq_lane_read_k6_bl(words, g);",
        "const uint end = W * (g + 1u);",
        "const uint prev = (last == 0u) ? (W - 1u) : (last - 1u);",
        "const uint third = (prev == 0u) ? (W - 1u) : (prev - 1u);",
        "const uint s = (0u - end) & 31u;",
        "x = stq_w6e_funnel(words[last], b, s);",
        "y = (N == 48u) ? (b >> s) : stq_w6e_funnel(b, words[third], s);",
        "const uint hi = (x >> 16u) | (y << 16u);",
    ] {
        assert!(t.contains(frag), "{frag}");
    }
    for k in 0..4 {
        let want = format!(
            "p{k} = stq_unscaled_n<N>(uint2(stq_w6e_pick<stq_lane_sh(N, {}u)>(x, y, hi), stq_w6e_pick<stq_lane_sh(N, {}u)>(x, y, hi)));",
            2 * k,
            2 * k + 1
        );
        assert!(t.contains(&want), "missing ordered slot pair: {want}");
    }
    assert!(!t.contains("stq_funnel32") && !t.contains("stq_lane_read<"));
    // The window mask the bit-exactness proof relies on.
    assert!(src.contains("constant constexpr uint STQ_WINDOW_MASK = 0x7FFFu;"));
    assert!(src.contains("cw &= uint2(STQ_WINDOW_MASK);"));
}

#[test]
fn wave6e_k6_smat_mtile64_grid_layout_and_bounds() {
    assert_eq!((W6D_K6_MTILE, W6D_K6_THREADS), (64, 256));
    assert_eq!(
        (
            W6D_MOE_MTILE,
            W6D_MOE_THREADS,
            W6D_TG_BYTES,
            W6D_MOE_TG_BYTES
        ),
        (64, 256, 4096, 8192)
    );
    assert_eq!(w6d_threads("k_stq_k6_smat_w6d"), 256);
    assert_eq!(w6d_threads("k_stq_egu_smat_w6d"), 256);
    assert_eq!(w6d_threads("k_stq_edn_smat_w6d"), 256);
    for n in [128usize, 256, 2048, 4096] {
        let ot = n / 16;
        for mt in (1..=300).chain([2047, 2048, 4096]) {
            let (gx, gy) = w6d_k6_grid(n, mt);
            assert_eq!((gx, gy), (n / 128, mt.div_ceil(64)));
            let mut rows = 0;
            for ty in 0..gy {
                let m0 = ty * W6D_K6_MTILE;
                assert!(m0 < mt);
                let m_tile = W6D_K6_MTILE.min(mt - m0);
                let mb_r = w6d_mb_r(m_tile);
                assert!((1..=8).contains(&mb_r) && (mb_r - 1) * 8 < m_tile && m_tile <= mb_r * 8);
                // 2 x MB_R FP32 accumulators (<= 16) and 2 (a) x 2 + 2 (b0, b1) half fragments per SG.
                assert!(2 * mb_r <= 16);
                rows += m_tile;
            }
            assert_eq!(rows, mt);
            // Every trellis tile owned by exactly one (TG x, SG).
            let mut tiles = vec![0u8; ot];
            for blk_n in 0..gx {
                for sg in 0..8 {
                    tiles[blk_n * 8 + sg] += 1;
                }
            }
            assert!(tiles.iter().all(|&c| c == 1));
        }
    }
    // Spill column map sg * 16 + nb * 8 + fm and the one-row-per-SG epilogue cover the 8 x 128 block once.
    let mut cols = [0u8; 128];
    for sg in 0..8 {
        for nb in 0..2 {
            for fm in 0..8 {
                cols[sg * 16 + nb * 8 + fm] += 1;
            }
        }
    }
    assert!(cols.iter().all(|&c| c == 1));
    let src = wave6d_smat_library_src(&ModelCfg::qwen4_35b());
    let k = body(&src, "kernel void k_stq_k6_smat_w6d(");
    for mb in 1..=7 {
        assert!(k.contains(&format!("case {}u: stq_w6d_k6_run<{mb}u>(", mb - 1)));
    }
    assert!(k.contains("default: stq_w6d_k6_run<8u>("));
    assert!(src.contains("constant constexpr uint STQ_W6D_K6_MTILE = 64u;"));
    assert!(src.contains("constant constexpr uint STQ_W6D_MTILE = 64u;"));
    let run = body(&src, "static inline void stq_w6d_k6_run(");
    assert!(run.contains("simdgroup_matrix<float, 8, 8> acc[2][MB_R];"));
    assert!(run.contains("simdgroup_matrix<half, 8, 8> a[2][2];"));
    assert!(run.contains("stq_w6d_a_frags<96u, 1u>(wp, g, a);"));
    assert!(run.contains("stq_w6d_mma_step<2u, MB_R>("));
    assert!(run.contains("stq_w6d_spill<2u, MB_R>(sm, acc, mb, sg, fm, fn, 4096.0f);"));
    assert!(run.contains("const uint r = sg;") && run.contains("const uint sg_col = sg * 16u;"));
    assert!(k.contains("const device uint* wp = trellis + (blk_n * 8u + sg) * 48u;"));
    assert_eq!(run.matches("threadgroup_barrier").count(), 2);
    let enc = include_str!("../eng/enc_wave6d.rs");
    assert!(enc.contains("MTLSize::new(W6D_K6_THREADS, 1, 1),"));
    assert!(enc.contains("p.max_total_threads_per_threadgroup() >= need,"));
}

#[test]
#[should_panic(expected = "w6d_mb_r: rows=65")]
fn wave6e_mb_r_rejects_rows_beyond_mtile64() {
    w6d_mb_r(65);
}

const TOPK: usize = 8;

/// Previous `k_moe_write_w6` (one thread per `c in 0..HC * D`) vs the Wave 6E-2 column-major form; returns `h`.
#[allow(clippy::too_many_arguments)]
fn moe_write(
    pd: &[f32],
    ew: &[f32],
    eid: &[u32],
    ne: u32,
    d: usize,
    g: f32,
    inj: &[f32],
    h: &[f32],
    col_major: bool,
) -> Vec<f32> {
    let sg = 1.0f32 / (1.0 + (-g).exp());
    let mut out = h.to_vec();
    let a_of = |i: usize| {
        let mut a = 0f32;
        for k in 0..TOPK {
            if eid[k] < ne {
                a += pd[k * d + i] * ew[k];
            }
        }
        a
    };
    if col_major {
        for i in 0..d {
            let val = a_of(i) + sg * pd[TOPK * d + i];
            for (s, inj_s) in inj.iter().enumerate() {
                out[s * d + i] += val * inj_s;
            }
        }
    } else {
        for (c, o) in out.iter_mut().enumerate() {
            let i = c % d;
            *o += (a_of(i) + sg * pd[TOPK * d + i]) * inj[c / d];
        }
    }
    out
}

#[test]
fn wave6e_moe_write_grid_coverage_and_column_major_model() {
    assert_eq!(W6E_MOE_WRITE_ONE_TG_M, 64);
    for d in [128usize, 384, 2048, 4096] {
        let d4 = d / 4;
        for mt in [1usize, 7, 63, 64, 65, 2048] {
            let gx = w6e_moe_write_grid_x(d, mt);
            assert_eq!(gx, if mt >= 64 { 1 } else { d4.div_ceil(256) });
            // Loop `i4 = tgp.x * 256 + tid; i4 < D4; i4 += gx * 256` visits every float4 column once per token.
            let mut seen = vec![0u8; d4];
            for tx in 0..gx {
                for tid in 0..256 {
                    let mut i4 = tx * 256 + tid;
                    while i4 < d4 {
                        seen[i4] += 1;
                        i4 += gx * 256;
                    }
                }
            }
            assert!(seen.iter().all(|&c| c == 1), "d={d} mt={mt}");
        }
    }
    let cfg = ModelCfg::qwen4_35b();
    assert_eq!(w6e_moe_write_grid_x(cfg.d, 2048), 1);
    assert_eq!(w6e_moe_write_grid_x(cfg.d, 63), (cfg.d / 4).div_ceil(256));
    // Same per-element arithmetic (bitwise) with poisoned pd rows on dropped slots.
    let (d, hc, ne) = (96usize, 4usize, 64u32);
    let mut next = rng(0x6E2);
    let mut f = || (next() % 4096) as f32 / 1024.0 - 2.0;
    let eid = [3, u32::MAX, 7, ne, 1, ne + 100, 63, 0];
    let ew: Vec<f32> = (0..TOPK).map(|_| f()).collect();
    let inj: Vec<f32> = (0..hc).map(|_| f()).collect();
    let h: Vec<f32> = (0..hc * d).map(|_| f()).collect();
    let mut pd: Vec<f32> = (0..(TOPK + 1) * d).map(|_| f()).collect();
    for k in (0..TOPK).filter(|&k| eid[k] >= ne) {
        pd[k * d..(k + 1) * d].fill(f32::NAN);
    }
    let old = moe_write(&pd, &ew, &eid, ne, d, 0.37, &inj, &h, false);
    let new = moe_write(&pd, &ew, &eid, ne, d, 0.37, &inj, &h, true);
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&new), bits(&old));
    assert!(new.iter().all(|v| v.is_finite()));
    // MSL contract: bindings 0..7 unchanged, one sgw . x pass, one `part` read per (k, i), HC streams per column.
    let src = wave6a_library_src(&cfg);
    let k = body(&src, "kernel void k_moe_write_w6(");
    for (i, b) in ["part", "ew", "sgw", "x", "inj", "h", "eid", "cfg"]
        .iter()
        .enumerate()
    {
        assert!(k.contains(&format!("{b} [[buffer({i})]]")), "{b}");
    }
    for frag in [
        "uint2 tgn [[threadgroups_per_grid]],",
        "for (uint i = tid; i < STQ_D; i += 256u) d += as_type<float>(uint(sgw[i]) << 16) * x[i];",
        "for (uint k = 0u; k < 8u; k++) g += red[k];",
        "const float sg_val = 1.0f / (1.0f + exp(-g));",
        "for (uint i4 = tgp.x * 256u + tid; i4 < D4; i4 += tgn.x * 256u) {",
        "const float4 val = a + sg_val * part4[STQ_TOPK * D4 + i4];",
        "for (uint s = 0u; s < STQ_HC; s++) h4[s * D4 + i4] += val * inj_r[s];",
    ] {
        assert!(k.contains(frag), "{frag}");
    }
    assert_eq!(k.matches("part4[").count(), 2);
    assert_eq!(k.matches("threadgroup_barrier").count(), 1);
    let enc = include_str!("../eng/enc_wave6a.rs");
    assert!(enc.contains("let gx = crate::stq_kern::msl_wave6e::w6e_moe_write_grid_x(mcfg.d, mt);"));
    assert!(enc.contains("MTLSize::new(gx as u64, mt as u64, 1),"));
}

#[cfg(target_os = "macos")]
mod gpu_parity {
    use super::*;
    use metal::*;

    struct GpuRng(u64);
    impl GpuRng {
        fn u32(&mut self) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0 as u32
        }
        fn f(&mut self, lo: f32, hi: f32) -> f32 {
            lo + (hi - lo) * (self.u32() as f32 / u32::MAX as f32)
        }
        fn bf16(&mut self, lo: f32, hi: f32) -> u16 {
            (self.f(lo, hi).to_bits() >> 16) as u16
        }
        fn f16(&mut self, lo: f32, hi: f32) -> u16 {
            crate::stq::f32_to_f16(self.f(lo, hi))
        }
    }

    fn mk_buf<T: Copy>(dev: &Device, v: &[T]) -> Buffer {
        let n = std::mem::size_of_val(v).max(16);
        let b = dev.new_buffer(n as u64, MTLResourceOptions::StorageModeShared);
        unsafe {
            std::ptr::copy_nonoverlapping(
                v.as_ptr() as *const u8,
                b.contents() as *mut u8,
                std::mem::size_of_val(v),
            );
        }
        b
    }

    fn mk_zbuf(dev: &Device, bytes: usize) -> Buffer {
        let n = bytes.max(16);
        let b = dev.new_buffer(n as u64, MTLResourceOptions::StorageModeShared);
        unsafe { std::ptr::write_bytes(b.contents() as *mut u8, 0, n) };
        b
    }

    fn read_slice<T: Copy + Default>(b: &Buffer, len: usize) -> Vec<T> {
        let mut out = vec![T::default(); len];
        unsafe { std::ptr::copy_nonoverlapping(b.contents() as *const T, out.as_mut_ptr(), len) };
        out
    }

    fn pipe(dev: &Device, lib: &Library, name: &str) -> ComputePipelineState {
        let f = lib
            .get_function(name, None)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        dev.new_compute_pipeline_state_with_function(&f)
            .unwrap_or_else(|e| panic!("{name}: {e}"))
    }

    fn bind(e: &ComputeCommandEncoderRef, bufs: &[&BufferRef]) {
        for (i, &b) in bufs.iter().enumerate() {
            e.set_buffer(i as u64, Some(b), 0);
        }
    }

    fn enc_ia(
        e: &ComputeCommandEncoderRef,
        p: &ComputePipelineState,
        bufs: &[&BufferRef],
        w6: &[u32; 4],
        ia: &Buffer,
        ia_off: u64,
        thr: u64,
    ) {
        e.set_compute_pipeline_state(p);
        bind(e, bufs);
        e.set_bytes(bufs.len() as u64, 16, w6.as_ptr() as *const _);
        e.dispatch_thread_groups_indirect(ia, ia_off, MTLSize::new(thr, 1, 1));
    }

    /// Metal GPU parity for Wave 6K-1 MoE sorted+fused (`k_stq_egu_smat_w6d(w6.w=1)` + `k_stq_moe_act_pre_dn_w6`
    /// + `k_stq_edn_smat_w6d` covering TGSM `MB_R>=4` and L1 `MB_R<=3`) and vectorized `k_moe_write_w6`.
    #[test]
    #[ignore = "Metal GPU parity test; run under qrun.sh gpu --timeout 180 --"]
    fn wave6k1_metal_gpu_moe_smat_fusion_and_write_parity() {
        let dev = Device::system_default().expect("Apple Silicon Metal device");
        let q = dev.new_command_queue();
        let cfg = ModelCfg::qwen4_35b();
        let opts = CompileOptions::new();
        opts.set_fast_math_enabled(false);
        let w6a_lib = dev
            .new_library_with_source(&wave6a_library_src(&cfg), &opts)
            .expect("wave6a");
        let w6d_lib = dev
            .new_library_with_source(&wave6d_smat_library_src(&cfg), &opts)
            .expect("wave6d");
        let mut r = GpuRng(0x6B1_A001);

        // 1. Wave 6K-1 sorted+fused SMAT (MTILE=64: cnt=64,37 TGSM + 13,14 L1) vs independent Wave 6A m32_w6 (non-TGSM).
        {
            let (d, inter, topk, ne) = (cfg.d, cfg.inter, cfg.topk, cfg.ne);
            let (m, nslots) = (16usize, 16 * topk);
            let (slot_cap, xh_rows, rate_n, n_exp) = (nslots, nslots + 64, 64usize, 4usize);
            let mk_t = |v: &[(u32, u32, u32)]| -> Vec<[u32; 4]> {
                v.iter().map(|&(e, st, c)| [e, st, c, 0]).collect()
            };
            let tiles = mk_t(&[(0, 0, 64), (1, 64, 37), (2, 101, 13), (3, 114, 14)]);
            let tiles_ref = mk_t(&[
                (0, 0, 32),
                (0, 32, 32),
                (1, 64, 32),
                (1, 96, 5),
                (2, 101, 13),
                (3, 114, 14),
            ]);
            let slots: Vec<u32> = (0..nslots as u32)
                .map(|i| (i * 37 + 11) % (nslots as u32))
                .collect();
            let (n_tiles, n_tiles_ref) = (tiles.len() as u32, tiles_ref.len() as u32);
            let (gu_t, dn_t) = (
                (d / 16) * (inter / 16) * rate_n,
                (inter / 16) * (d / 16) * rate_n,
            );
            let tr_gu: Vec<u16> = (0..n_exp * 2 * gu_t).map(|_| r.u32() as u16).collect();
            let tr_dn: Vec<u16> = (0..n_exp * dn_t).map(|_| r.u32() as u16).collect();
            let su_gu: Vec<u16> = (0..n_exp * 2 * d).map(|_| r.f16(-1.2, 1.2)).collect();
            let sv_gu: Vec<u16> = (0..n_exp * 2 * inter).map(|_| r.f16(-1.2, 1.2)).collect();
            let su_dn: Vec<u16> = (0..n_exp * inter).map(|_| r.f16(-1.2, 1.2)).collect();
            let sv_dn: Vec<u16> = (0..n_exp * d).map(|_| r.f16(-1.2, 1.2)).collect();
            let mk_em =
                |k: usize, tr_off: usize, su_off: usize, sv_off: usize| crate::stq::StqExpertMeta {
                    rate_n: rate_n as u16,
                    group_idx: 0,
                    local_e: k as u16,
                    _pad: 0,
                    trellis_u16_off: tr_off as u64,
                    suh_off: su_off as u64,
                    svh_off: sv_off as u64,
                };
            let em_g: Vec<_> = (0..ne)
                .map(|e| {
                    let k = e.min(n_exp - 1);
                    mk_em(k, k * 2 * gu_t, k * 2 * d, k * 2 * inter)
                })
                .collect();
            let em_d: Vec<_> = (0..ne)
                .map(|e| {
                    let k = e.min(n_exp - 1);
                    mk_em(k, k * dn_t, k * inter, k * d)
                })
                .collect();
            let x: Vec<f32> = (0..m * d).map(|_| r.f(-1.2, 1.2)).collect();
            let ia = [
                (inter / 128) as u32,
                n_tiles,
                2,
                0,
                (d / 128) as u32,
                n_tiles,
                1,
                0,
            ];
            let ia_ref = [
                (inter / 128) as u32,
                n_tiles_ref,
                2,
                0,
                (d / 128) as u32,
                n_tiles_ref,
                1,
                0,
            ];
            let (b_tr_gu, b_tr_dn) = (mk_buf(&dev, &tr_gu), mk_buf(&dev, &tr_dn));
            let (b_su_gu, b_sv_gu) = (mk_buf(&dev, &su_gu), mk_buf(&dev, &sv_gu));
            let (b_su_dn, b_sv_dn) = (mk_buf(&dev, &su_dn), mk_buf(&dev, &sv_dn));
            let (b_em_g, b_em_d) = (mk_buf(&dev, &em_g), mk_buf(&dev, &em_d));
            let (b_x, b_tiles, b_tref, b_slots) = (
                mk_buf(&dev, &x),
                mk_buf(&dev, &tiles),
                mk_buf(&dev, &tiles_ref),
                mk_buf(&dev, &slots),
            );
            let (b_nt, b_nt_ref, b_ia, b_ia_ref) = (
                mk_buf(&dev, &[n_tiles, 0, 0, 0]),
                mk_buf(&dev, &[n_tiles_ref, 0, 0, 0]),
                mk_buf(&dev, &ia),
                mk_buf(&dev, &ia_ref),
            );
            let (b_xh_gu, b_xh_gu_r, b_sc, b_sc_r, b_sc_new) = (
                mk_zbuf(&dev, 2 * xh_rows * d * 2),
                mk_zbuf(&dev, 2 * xh_rows * d * 2),
                mk_zbuf(&dev, 2 * xh_rows * 4),
                mk_zbuf(&dev, 2 * xh_rows * 4),
                mk_zbuf(&dev, 2 * xh_rows * 4),
            );
            let (b_gu_ref, b_gu_new) = (
                mk_zbuf(&dev, 2 * slot_cap * inter * 4),
                mk_zbuf(&dev, 2 * slot_cap * inter * 4),
            );
            let b_act_ref = mk_zbuf(&dev, slot_cap * inter * 4);
            let (b_xh_dn_ref, b_xh_dn_new) = (
                mk_zbuf(&dev, xh_rows * inter * 2),
                mk_zbuf(&dev, xh_rows * inter * 2),
            );
            let (b_pd_ref, b_pd_new) = (
                mk_zbuf(&dev, m * (topk + 1) * d * 4),
                mk_zbuf(&dev, m * (topk + 1) * d * 4),
            );
            let (w6_ref, w6_0, w6_1) = (
                [xh_rows as u32, slot_cap as u32, 32, 0],
                [xh_rows as u32, slot_cap as u32, 64, 0],
                [xh_rows as u32, slot_cap as u32, 64, 1],
            );
            let (p_pre_gu, p_egu_r, p_egu, p_act_pf, p_pre_dn, p_act_pre, p_edn_r, p_edn) = (
                pipe(&dev, &w6a_lib, "k_stq_moe_h128_pre_gu_w6"),
                pipe(&dev, &w6a_lib, "k_stq_egu_mma_h_m32_w6"),
                pipe(&dev, &w6d_lib, "k_stq_egu_smat_w6d"),
                pipe(&dev, &w6a_lib, "k_stq_egu_act_pf"),
                pipe(&dev, &w6a_lib, "k_stq_moe_h128_pre_dn_w6"),
                pipe(&dev, &w6a_lib, "k_stq_moe_act_pre_dn_w6"),
                pipe(&dev, &w6a_lib, "k_stq_edn_mma_h_m32_w6"),
                pipe(&dev, &w6d_lib, "k_stq_edn_smat_w6d"),
            );
            metal::objc::rc::autoreleasepool(|| {
                let cb = q.new_command_buffer();
                let e = cb.new_compute_command_encoder();
                let ia_r =
                    |p, bs: &[&BufferRef], off, tg| enc_ia(e, p, bs, &w6_ref, &b_ia_ref, off, tg);
                let ia = |p, bs: &[&BufferRef], w6, off, tg| enc_ia(e, p, bs, w6, &b_ia, off, tg);
                let b_pgu_r: [&BufferRef; 8] = [
                    &b_su_gu, &b_em_g, &b_x, &b_xh_gu_r, &b_sc_r, &b_tref, &b_slots, &b_nt_ref,
                ];
                let b_g0: [&BufferRef; 9] = [
                    &b_tr_gu, &b_sv_gu, &b_em_g, &b_xh_gu_r, &b_sc_r, &b_gu_ref, &b_tref, &b_slots,
                    &b_nt_ref,
                ];
                let b_pgu: [&BufferRef; 8] = [
                    &b_su_gu, &b_em_g, &b_x, &b_xh_gu, &b_sc, &b_tiles, &b_slots, &b_nt,
                ];
                let b_g1: [&BufferRef; 9] = [
                    &b_tr_gu, &b_sv_gu, &b_em_g, &b_xh_gu, &b_sc, &b_gu_new, &b_tiles, &b_slots,
                    &b_nt,
                ];
                let (dr, dn, s, t, tr, sl) = (
                    &b_xh_dn_ref,
                    &b_xh_dn_new,
                    &b_sc_new,
                    &b_tiles,
                    &b_tref,
                    &b_slots,
                );
                let b_pdn: [&BufferRef; 8] = [
                    &b_su_dn, &b_em_d, &b_act_ref, dr, &b_sc_r, tr, sl, &b_nt_ref,
                ];
                let b_d0: [&BufferRef; 9] = [
                    &b_tr_dn, &b_sv_dn, &b_em_d, dr, &b_sc_r, &b_pd_ref, tr, sl, &b_nt_ref,
                ];
                let b_ap: [&BufferRef; 7] = [&b_su_dn, &b_em_d, &b_gu_new, dn, s, t, &b_nt];
                let b_d1: [&BufferRef; 9] =
                    [&b_tr_dn, &b_sv_dn, &b_em_d, dn, s, &b_pd_new, t, sl, &b_nt];
                ia_r(&p_pre_gu, &b_pgu_r, 16, 128);
                ia_r(&p_egu_r, &b_g0, 0, 128);
                ia(&p_pre_gu, &b_pgu, &w6_0, 16, 128);
                ia(&p_egu, &b_g1, &w6_1, 0, 256);
                let nsl32 = nslots as u32;
                e.set_compute_pipeline_state(&p_act_pf);
                bind(e, &[&b_gu_ref, &b_act_ref]);
                e.set_bytes(2, 4, &nsl32 as *const u32 as *const _);
                e.dispatch_thread_groups(
                    MTLSize::new(inter.div_ceil(256) as u64, nslots as u64, 1),
                    MTLSize::new(256, 1, 1),
                );
                ia_r(&p_pre_dn, &b_pdn, 16, 128);
                ia_r(&p_edn_r, &b_d0, 16, 128);
                ia(&p_act_pre, &b_ap, &w6_0, 16, 128);
                ia(&p_edn, &b_d1, &w6_0, 16, 256);
                e.end_encoding();
                cb.commit();
                cb.wait_until_completed();
                assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);
            });
            let (pd_ref, pd_new): (Vec<f32>, Vec<f32>) = (
                read_slice(&b_pd_ref, m * (topk + 1) * d),
                read_slice(&b_pd_new, m * (topk + 1) * d),
            );
            let max_ref = pd_ref.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
            assert!(max_ref > 1e-2, "degenerate MoE output");
            for (i, (&a, &b)) in pd_new.iter().zip(&pd_ref).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "MoE mismatch at {i}: {a} vs {b}");
            }
            eprintln!("W6K1 MoE GPU sorted+fused (cnt=64,37,13,14): 0-ULP bit-exact (max_ref={max_ref:.3e})");
        }

        // 2. Vectorized k_moe_write_w6 (incl. invalid eid >= ne + NaN poison)
        {
            let (d, hc, topk, ne, m) = (cfg.d, cfg.hc, cfg.topk, cfg.ne as u32, 67usize);
            let mut pd: Vec<f32> = (0..m * (topk + 1) * d).map(|_| r.f(-1.0, 1.0)).collect();
            let ew: Vec<f32> = (0..m * topk).map(|_| r.f(0.05, 0.25)).collect();
            let mut eid: Vec<u32> = (0..m * topk).map(|i| (i as u32 * 7) % ne).collect();
            eid[3] = ne;
            pd[3 * d..4 * d].fill(f32::NAN);
            let sgw: Vec<u16> = (0..d).map(|_| r.bf16(-0.5, 0.5)).collect();
            let x: Vec<f32> = (0..m * d).map(|_| r.f(-1.0, 1.0)).collect();
            let inj: Vec<f32> = (0..m * hc).map(|_| r.f(0.2, 1.8)).collect();
            let h0: Vec<f32> = (0..m * hc * d).map(|_| r.f(-2.0, 2.0)).collect();
            let (b_pd, b_ew, b_sgw, b_x, b_inj, b_h, b_eid) = (
                mk_buf(&dev, &pd),
                mk_buf(&dev, &ew),
                mk_buf(&dev, &sgw),
                mk_buf(&dev, &x),
                mk_buf(&dev, &inj),
                mk_buf(&dev, &h0),
                mk_buf(&dev, &eid),
            );
            let p_mw = pipe(&dev, &w6a_lib, "k_moe_write_w6");
            let run_mw = |bufs: &[&BufferRef], rows: u64| {
                metal::objc::rc::autoreleasepool(|| {
                    let cb = q.new_command_buffer();
                    let e = cb.new_compute_command_encoder();
                    e.set_compute_pipeline_state(&p_mw);
                    bind(e, bufs);
                    e.set_bytes(7, 16, [ne, 0, 0, 0].as_ptr() as *const _);
                    e.dispatch_thread_groups(MTLSize::new(1, rows, 1), MTLSize::new(256, 1, 1));
                    e.end_encoding();
                    cb.commit();
                    cb.wait_until_completed();
                    assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);
                });
            };
            run_mw(
                &[&b_pd, &b_ew, &b_sgw, &b_x, &b_inj, &b_h, &b_eid],
                m as u64,
            );
            let got: Vec<f32> = read_slice(&b_h, h0.len());
            let mut max_abs = 0.0f32;
            for t in 0..m {
                let g: f64 = (0..d)
                    .map(|i| f32::from_bits((sgw[i] as u32) << 16) as f64 * x[t * d + i] as f64)
                    .sum();
                let want = moe_write(
                    &pd[t * (topk + 1) * d..(t + 1) * (topk + 1) * d],
                    &ew[t * topk..(t + 1) * topk],
                    &eid[t * topk..(t + 1) * topk],
                    ne,
                    d,
                    g as f32,
                    &inj[t * hc..(t + 1) * hc],
                    &h0[t * hc * d..(t + 1) * hc * d],
                    true,
                );
                for (a, b) in got[t * hc * d..(t + 1) * hc * d].iter().zip(&want) {
                    assert!(a.is_finite());
                    max_abs = max_abs.max((a - b).abs());
                }
            }
            assert!(max_abs < 1e-5, "k_moe_write_w6 max_abs={max_abs:e}");
            // Verify original scalar per-lane sgw*x cancellation order: (0, 1, 256) = (2^24, 1, -2^24) -> g = 1.
            let (sgw_c, mut x_c, mut pd_c) = (
                vec![0x3f80u16; d],
                vec![0.0f32; d],
                vec![0.0f32; (topk + 1) * d],
            );
            (x_c[0], x_c[1], x_c[256], pd_c[topk * d]) = (16_777_216.0, 1.0, -16_777_216.0, 1.0);
            let (b_pd_c, b_ew_c, b_sgw_c, b_x_c, b_inj_c, b_h_c, b_eid_c) = (
                mk_buf(&dev, &pd_c),
                mk_buf(&dev, &vec![0.0f32; topk]),
                mk_buf(&dev, &sgw_c),
                mk_buf(&dev, &x_c),
                mk_buf(&dev, &vec![1.0f32; hc]),
                mk_buf(&dev, &vec![0.0f32; hc * d]),
                mk_buf(&dev, &vec![ne; topk]),
            );
            run_mw(
                &[
                    &b_pd_c, &b_ew_c, &b_sgw_c, &b_x_c, &b_inj_c, &b_h_c, &b_eid_c,
                ],
                1,
            );
            let got_c: Vec<f32> = read_slice(&b_h_c, 1);
            let want_sg = 1.0f32 / (1.0 + (-1.0f32).exp());
            assert!(
                (got_c[0] - want_sg).abs() < 1e-6,
                "sgw*x lane order regressed: got={} want={want_sg}",
                got_c[0]
            );
            eprintln!(
                "W6K1 k_moe_write_w6 GPU (M={m}, NaN+cancel): max_abs={max_abs:.3e} sg={:.6}",
                got_c[0]
            );
        }
    }
}
