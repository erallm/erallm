//! Wave 6M GPU parity: `k_stq_k6_h128_pre_sg_w6m` (1 SG / row, 8 rows / TG) is byte-identical to
//! `k_stq_k6_h128_pre_w6i` (1 row / TG) for every `K <= 512` shape, both input layouts, ragged `M`
//! (`M % 8 != 0` tail TGs), non-128-multiple `x_stride` (incl. odd `K + 1`: 4-byte-aligned rows), finite-range
//! edges `|x| = 32768`, all-zero rows (`xsc` floor), tiny rows, an impulse rounding to the smallest FP16
//! subnormal (`0x0001`, catches FTZ), and non-finite rows (`+Inf` / `NaN` -> zero `xo`, `xsc = NaN`); rows
//! `>= M` stay untouched. Both kernels are also checked against an exact-op-order FP32 CPU reference (<= 1 FP16 ulp).

use super::super::K_K6_PRE_SG;
use super::*;

/// One pre dispatch into fresh `xo` / `xsc` buffers pre-filled with `fill`; returns `(xo bytes, xsc bits)`.
#[allow(clippy::too_many_arguments)]
fn run_pre(
    dev: &Device,
    q: &CommandQueue,
    mps: &MpsPfScr,
    sg: bool,
    (x_buf, suh_buf): (&Buffer, &Buffer),
    (k, m, x_stride, ksliced): (usize, usize, usize, bool),
    fill: u8,
) -> (Vec<u8>, Vec<u32>) {
    let pad = 8;
    let xo = dev.new_buffer(
        ((m + pad) * k * 2) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let xsc = dev.new_buffer(
        ((m + pad) * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    unsafe {
        std::ptr::write_bytes(xo.contents() as *mut u8, fill, (m + pad) * k * 2);
        std::ptr::write_bytes(xsc.contents() as *mut u8, fill, (m + pad) * 4);
    }
    metal::objc::rc::autoreleasepool(|| {
        let cb = q.new_command_buffer();
        let e = cb.new_compute_command_encoder();
        let (kn, tgs) = if sg {
            (K_K6_PRE_SG, m.div_ceil(8))
        } else {
            (K_K6_PRE, m)
        };
        e.set_compute_pipeline_state(mps.pipe(kn));
        bind_bufs(e, &[(x_buf, 0), (suh_buf, 0), (&xo, 0), (&xsc, 0)]);
        let cfg = [k as u32, m as u32, x_stride as u32, ksliced as u32];
        e.set_bytes(4, 16, cfg.as_ptr() as *const _);
        e.dispatch_thread_groups(MTLSize::new(tgs as u64, 1, 1), MTLSize::new(256, 1, 1));
        e.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        assert_cb_completed(cb, kn);
    });
    let n_xo = (m + pad) * k * 2;
    let xo_v = unsafe { std::slice::from_raw_parts(xo.contents() as *const u8, n_xo) }.to_vec();
    let xsc_v =
        unsafe { std::slice::from_raw_parts(xsc.contents() as *const u32, m + pad) }.to_vec();
    (xo_v, xsc_v)
}

#[test]
#[ignore = "Metal GPU parity test; run under qrun.sh gpu --timeout 180 --"]
fn wave6m_metal_gpu_k6_pre_sg_byte_identical() {
    let dev = Device::system_default().expect("Apple Silicon Metal device");
    let q = dev.new_command_queue();
    let mps = MpsPfScr::try_new(&dev, &ModelCfg::qwen4_35b(), 128).expect("MpsPfScr::try_new");
    let mut cases = 0usize;
    for k in [128usize, 256, 384, 512] {
        for m in [1usize, 7, 8, 9, 67, 513, 4096] {
            // ksliced (K <= 512 is one 1024-col slice): x[t * 1024 + c]; row-major: strides k + 1 / k + 4.
            for (ksliced, x_stride) in [(false, k + 1), (false, k + 4), (true, 1024)] {
                let mut rng = Rng(0x6D_0001 ^ (k as u64) ^ ((m as u64) << 20) ^ x_stride as u64);
                let mut x: Vec<f32> = (0..m * x_stride).map(|_| rng.f32(-1.5, 1.5)).collect();
                let row = |x: &mut Vec<f32>, t: usize, f: &dyn Fn(usize) -> f32| {
                    if t < m {
                        (0..k).for_each(|c| x[t * x_stride + c] = f(c));
                    }
                };
                row(&mut x, 0, &|c| {
                    if c % 3 == 0 {
                        32768.0
                    } else {
                        -32768.0 + c as f32
                    }
                });
                row(&mut x, 1, &|_| 0.0);
                row(&mut x, 2, &|c| if c == k - 1 { f32::INFINITY } else { 1.0 });
                row(&mut x, 3, &|c| if c == 5 { f32::NAN } else { -2.0 });
                row(&mut x, 4, &|c| 1e-30 * (c as f32 - 7.0));
                row(&mut x, 6, &|c| if c == 0 { f32::NEG_INFINITY } else { 0.5 });
                let suh: Vec<u16> = (0..k).map(|_| rng.f16(-1.5, 1.5)).collect();
                // Row 5: impulse at the max-|suh| column scaled so every rotated output of its 128-block is
                // exactly `+-2^-24` (sc = 1e-6 floor; H128 of an impulse is `v / sqrt(128)` everywhere).
                let c_imp = (0..k)
                    .max_by(|&a, &b| {
                        f16_to_f32(suh[a])
                            .abs()
                            .total_cmp(&f16_to_f32(suh[b]).abs())
                    })
                    .unwrap();
                let a_imp =
                    (2f64.powi(-24) * 128f64.sqrt() * 1e-6 / f16_to_f32(suh[c_imp]) as f64) as f32;
                row(&mut x, 5, &|c| if c == c_imp { a_imp } else { 0.0 });
                let (x_buf, suh_buf) = (buf_from_slice(&dev, &x), buf_from_slice(&dev, &suh));
                let shape = (k, m, x_stride, ksliced);
                let (xo_a, sc_a) = run_pre(&dev, &q, &mps, false, (&x_buf, &suh_buf), shape, 0xAB);
                let (xo_b, sc_b) = run_pre(&dev, &q, &mps, true, (&x_buf, &suh_buf), shape, 0xAB);
                let tag = format!("K={k} M={m} ksliced={ksliced} x_stride={x_stride}");
                assert_eq!(
                    xo_a[..m * k * 2],
                    xo_b[..m * k * 2],
                    "{tag}: xo bytes differ"
                );
                assert_eq!(sc_a[..m], sc_b[..m], "{tag}: xsc bits differ");
                assert!(
                    xo_b[m * k * 2..].iter().all(|&v| v == 0xAB),
                    "{tag}: SG wrote rows >= M"
                );
                assert!(
                    sc_b[m..].iter().all(|&v| v == 0xABAB_ABAB),
                    "{tag}: SG wrote xsc >= M"
                );
                // Edge semantics (also pinned on the production kernel): non-finite rows -> NaN scale + zero xo.
                for t in [2usize, 3, 6].into_iter().filter(|&t| t < m) {
                    assert!(
                        f32::from_bits(sc_b[t]).is_nan(),
                        "{tag}: row {t} xsc not NaN"
                    );
                    assert!(
                        xo_b[t * k * 2..(t + 1) * k * 2].iter().all(|&v| v == 0),
                        "{tag}: row {t}"
                    );
                }
                if m > 1 {
                    assert_eq!(
                        f32::from_bits(sc_b[1]),
                        1e-6,
                        "{tag}: zero row must use the 1e-6 floor"
                    );
                }
                if m > 0 {
                    assert_eq!(
                        f32::from_bits(sc_b[0]),
                        32768.0 / 1024.0 * max_abs_suh(&suh, k),
                        "{tag}"
                    );
                }
                if m > 5 {
                    let blk = c_imp / 128 * 128;
                    for c in blk..blk + 128 {
                        let h =
                            u16::from_le_bytes([xo_b[2 * (5 * k + c)], xo_b[2 * (5 * k + c) + 1]]);
                        assert_eq!(
                            h & 0x7FFF,
                            0x0001,
                            "{tag}: row 5 col {c} not the min FP16 subnormal (FTZ?)"
                        );
                    }
                }
                let reference = (&x[..], x_stride, &suh[..]);
                assert_pre_matches_ref(&tag, &xo_a, &sc_a, reference, (m, k));
                assert_pre_matches_ref(&tag, &xo_b, &sc_b, reference, (m, k));
                cases += 1;
            }
        }
    }
    assert_eq!(cases, 4 * 7 * 3);
    println!("wave6m k6 pre SG: {cases} shapes byte-identical to {K_K6_PRE}");
}

/// Row 0 holds `|x| = 32768` at every `c % 3 == 0` column, so its absmax is `32768 * max |suh[c]|` over those columns
/// unless a `-32768 + c` column times a larger `|suh|` wins; computed exactly in FP32 like the kernel.
fn max_abs_suh(suh: &[u16], k: usize) -> f32 {
    let amax = (0..k)
        .map(|c| {
            let x = if c % 3 == 0 {
                32768.0f32
            } else {
                -32768.0 + c as f32
            };
            (x * f16_to_f32(suh[c])).abs()
        })
        .fold(0.0f32, f32::max);
    amax / 32768.0
}

/// Bit-exact FP32 replica of MSL `w6i_h128_simd` on one 128-block: lane `l` holds columns `4l..4l+4`; butterfly
/// stages `bit = 1, 2, 4, 8, 16` (lower lane `v + p`, upper lane `p - v`), then the in-lane 4-point
/// `(s0 +- s2) * W6I_INV_SQRT128`, `(s1 +- s3) * W6I_INV_SQRT128` (fast math is off, so no reassociation).
fn h128_simd_f32(blk: &mut [f32]) {
    const INV_SQRT128: f32 = 0.088_388_35;
    let mut v = [[0.0f32; 4]; 32];
    (0..128).for_each(|i| v[i / 4][i % 4] = blk[i]);
    for bit in [1usize, 2, 4, 8, 16] {
        let prev = v;
        for (lane, lv) in v.iter_mut().enumerate() {
            let p = prev[lane ^ bit];
            let lower = lane & bit == 0;
            for j in 0..4 {
                lv[j] = if lower { lv[j] + p[j] } else { p[j] - lv[j] };
            }
        }
    }
    for (lane, lv) in v.iter().enumerate() {
        let (s0, s1, s2, s3) = (lv[0] + lv[1], lv[0] - lv[1], lv[2] + lv[3], lv[2] - lv[3]);
        let out = [s0 + s2, s1 + s3, s0 - s2, s1 - s3];
        (0..4).for_each(|j| blk[4 * lane + j] = out[j] * INV_SQRT128);
    }
}

/// CPU K6 pre reference for row `t` reproducing the kernel's FP32 op order: `x * suh`, `sc = max(absmax / 1024,
/// 1e-6)`, `inv = 1 / sc`, `H128(x * suh * inv)`, clamp `+-16384`, RTE to binary16. Non-finite row -> `(zeros, NaN)`.
fn cpu_pre_ref(x: &[f32], x_stride: usize, suh: &[u16], t: usize, k: usize) -> (Vec<u16>, f32) {
    let xs: Vec<f32> = (0..k)
        .map(|c| x[t * x_stride + c] * f16_to_f32(suh[c]))
        .collect();
    if xs.iter().any(|v| !v.is_finite()) {
        return (vec![0; k], f32::NAN);
    }
    let sc = (xs.iter().fold(0.0f32, |a, v| a.max(v.abs())) / 1024.0).max(1e-6);
    let inv = 1.0f32 / sc;
    let mut row: Vec<f32> = xs.iter().map(|&v| v * inv).collect();
    row.chunks_mut(128).for_each(h128_simd_f32);
    let h = row
        .iter()
        .map(|&v| f32_to_f16(v.clamp(-16384.0, 16384.0)))
        .collect();
    (h, sc)
}

/// Ordered FP16 bit distance (`+0.0` / `-0.0` are distance 0); panics on NaN operands.
fn f16_ulp_dist(a: u16, b: u16) -> u32 {
    let ord = |h: u16| {
        assert!(h & 0x7C00 != 0x7C00 || h & 0x03FF == 0, "NaN FP16 {h:#06x}");
        if h & 0x8000 != 0 {
            -i32::from(h & 0x7FFF)
        } else {
            i32::from(h)
        }
    };
    ord(a).abs_diff(ord(b))
}

/// GPU `xsc` must equal the reference bits; each FP16 `xo` within 1 ordered FP16 ulp of the exact-op-order FP32
/// reference; a non-finite row must be `xsc = NaN` with all-`0x0000` `xo` (no NaN anywhere in `xo`).
fn assert_pre_matches_ref(
    tag: &str,
    xo: &[u8],
    xsc: &[u32],
    (x, x_stride, suh): (&[f32], usize, &[u16]),
    (m, k): (usize, usize),
) {
    for t in 0..m {
        let (r, sc) = cpu_pre_ref(x, x_stride, suh, t, k);
        let g_sc = f32::from_bits(xsc[t]);
        assert!(
            g_sc.to_bits() == sc.to_bits() || (sc.is_nan() && g_sc.is_nan()),
            "{tag}: row {t} xsc {g_sc:e} != ref {sc:e}"
        );
        for (c, &rh) in r.iter().enumerate() {
            let i = 2 * (t * k + c);
            let g = u16::from_le_bytes([xo[i], xo[i + 1]]);
            if sc.is_nan() {
                assert_eq!(g, 0x0000, "{tag}: non-finite row {t} col {c}: xo {g:#06x}");
                continue;
            }
            let d = f16_ulp_dist(g, rh);
            assert!(
                d <= 1,
                "{tag}: row {t} col {c}: gpu {g:#06x} ref {rh:#06x} ({d} ulp)"
            );
        }
    }
}

/// Baseline `k_stq_k6_h128_pre_w6i` `K = 2048` register fast path (`nb == 16 && !ksliced`) with odd
/// `x_stride = 2049`: row 1 starts at float offset 2049 (4-byte aligned only), exercising the packed loads.
#[test]
#[ignore = "Metal GPU parity test; run under qrun.sh gpu --timeout 180 --"]
fn wave6m_metal_gpu_k6_pre_k2048_odd_stride() {
    let dev = Device::system_default().expect("Apple Silicon Metal device");
    let q = dev.new_command_queue();
    let mps = MpsPfScr::try_new(&dev, &ModelCfg::qwen4_35b(), 128).expect("MpsPfScr::try_new");
    let (k, m, x_stride) = (2048usize, 2usize, 2049usize);
    let mut rng = Rng(0x6D_2049);
    let mut x: Vec<f32> = (0..m * x_stride).map(|_| rng.f32(-1.5, 1.5)).collect();
    x[x_stride + 777] = 24.0; // row-1 outlier sets a scale distinct from row 0
    let suh: Vec<u16> = (0..k).map(|_| rng.f16(-1.5, 1.5)).collect();
    let (x_buf, suh_buf) = (buf_from_slice(&dev, &x), buf_from_slice(&dev, &suh));
    let shape = (k, m, x_stride, false);
    let (xo, sc) = run_pre(&dev, &q, &mps, false, (&x_buf, &suh_buf), shape, 0xAB);
    let tag = format!("K={k} M={m} x_stride={x_stride}");
    assert_pre_matches_ref(&tag, &xo, &sc, (&x[..], x_stride, &suh[..]), (m, k));
    assert_ne!(sc[0], sc[1], "{tag}: rows share a scale");
    assert!(
        xo[m * k * 2..].iter().all(|&v| v == 0xAB),
        "{tag}: wrote rows >= M"
    );
    assert!(
        sc[m..].iter().all(|&v| v == 0xABAB_ABAB),
        "{tag}: wrote xsc >= M"
    );
    println!("wave6m k6 pre K=2048 odd stride: 2 rows match CPU ref within 1 FP16 ulp");
}
