//! CPU-only numeric tests for the Wave 2 FP16-safe row prep (FP32 pre-scale before the H128 butterfly), the
//! factored FP16 GEMM, and the MoE prep row coverage.

use super::*;

/// Round to the nearest FP16 value (ties-to-even, subnormals, overflow to +-inf).
fn f16_round(x: f32) -> f32 {
    if !x.is_finite() {
        return x;
    }
    let a = x.abs();
    if a >= 65520.0 {
        return f32::INFINITY.copysign(x);
    }
    let q = if a < 6.103_515_6e-5 {
        5.960_464_5e-8f32
    } else {
        let e = ((a.to_bits() >> 23) & 0xff) as i32 - 127;
        2f32.powi(e - 10)
    };
    ((a / q).round_ties_even() * q).copysign(x)
}

/// Exact emulation of the MSL `stq_h128_simd` butterfly (32 lanes x float4).
fn h128_simd(v: &mut [[f64; 4]; 32]) {
    let inv = 0.088_388_347_648_318_45f64;
    let mut bit = 1usize;
    while bit <= 16 {
        let old = *v;
        for lane in 0..32 {
            let p = old[lane ^ bit];
            for j in 0..4 {
                v[lane][j] = if lane & bit == 0 {
                    old[lane][j] + p[j]
                } else {
                    p[j] - old[lane][j]
                };
            }
        }
        bit <<= 1;
    }
    for e in v.iter_mut() {
        let [x, y, z, w] = *e;
        let (s0, s1, s2, s3) = (x + y, x - y, z + w, z - w);
        *e = [
            (s0 + s2) * inv,
            (s1 + s3) * inv,
            (s0 - s2) * inv,
            (s1 - s3) * inv,
        ];
    }
}

/// Pre-rotation of one row in the `k_stq_*_pre` layout (element `bk * 128 + 4 * lane + j`).
fn rotate_row(x: &[f32], suh: &[f32]) -> Vec<f64> {
    let mut out = vec![0f64; x.len()];
    for bk in 0..x.len() / 128 {
        let mut v = [[0f64; 4]; 32];
        for (lane, e) in v.iter_mut().enumerate() {
            for (j, s) in e.iter_mut().enumerate() {
                let i = bk * 128 + 4 * lane + j;
                *s = x[i] as f64 * suh[i] as f64;
            }
        }
        h128_simd(&mut v);
        for (lane, e) in v.iter().enumerate() {
            for (j, s) in e.iter().enumerate() {
                out[bk * 128 + 4 * lane + j] = *s;
            }
        }
    }
    out
}

/// Epilogue of one 128-col output block (`acc[c]` at col `lane + 32 * j`, H128, then `svh`).
fn epilogue(acc: &[f64], svh: &[f32]) -> Vec<f64> {
    let mut v = [[0f64; 4]; 32];
    for (lane, e) in v.iter_mut().enumerate() {
        for (j, s) in e.iter_mut().enumerate() {
            *s = acc[lane + 32 * j];
        }
    }
    h128_simd(&mut v);
    let mut y = vec![0f64; 128];
    for (lane, e) in v.iter().enumerate() {
        for (j, s) in e.iter().enumerate() {
            y[lane + 32 * j] = s * svh[lane + 32 * j] as f64;
        }
    }
    y
}

/// Exact FP32 emulation of the MSL `stq_h128_simd` butterfly (32 lanes x float4).
fn h128_f32(v: &mut [[f32; 4]; 32]) {
    let inv = 0.088_388_35_f32;
    let mut bit = 1usize;
    while bit <= 16 {
        let old = *v;
        for lane in 0..32 {
            let p = old[lane ^ bit];
            for j in 0..4 {
                v[lane][j] = if lane & bit == 0 {
                    old[lane][j] + p[j]
                } else {
                    p[j] - old[lane][j]
                };
            }
        }
        bit <<= 1;
    }
    for e in v.iter_mut() {
        let [x, y, z, w] = *e;
        let (s0, s1, s2, s3) = (x + y, x - y, z + w, z - w);
        *e = [
            (s0 + s2) * inv,
            (s1 + s3) * inv,
            (s0 - s2) * inv,
            (s1 - s3) * inv,
        ];
    }
}

/// FP32 mirror of the MSL `stq_w2_row_pre` / `k_stq_k6_h128_pre` row prep: input absmax (non-finite -> +inf),
/// pre-scale `sc = max(absmax / 1024, 1e-6)`, then `half(H128(x * suh * (1 / sc)))`. Non-finite row: zeros + NaN.
fn prep_row_f32(x: &[f32], suh: &[f32]) -> (Vec<f32>, f32) {
    let prod: Vec<f32> = x.iter().zip(suh).map(|(a, b)| a * b).collect();
    let amax = prod.iter().fold(0f32, |m, &v| {
        m.max(if v.is_finite() {
            v.abs()
        } else {
            f32::INFINITY
        })
    });
    if !amax.is_finite() {
        return (vec![0.0; x.len()], f32::NAN);
    }
    let sc = pre_scale(amax);
    let inv = 1.0f32 / sc;
    let mut out = vec![0f32; x.len()];
    for bk in 0..x.len() / 128 {
        let mut v = [[0f32; 4]; 32];
        for (lane, e) in v.iter_mut().enumerate() {
            for (j, s) in e.iter_mut().enumerate() {
                *s = prod[bk * 128 + 4 * lane + j] * inv;
            }
        }
        h128_f32(&mut v);
        for (lane, e) in v.iter().enumerate() {
            for (j, s) in e.iter().enumerate() {
                out[bk * 128 + 4 * lane + j] = f16_round(s.clamp(-HALF_SAFE_MAX, HALF_SAFE_MAX));
            }
        }
    }
    (out, sc)
}

/// Exact FP32 mirror of the Wave 2 MMA epilogue: `stq_h128_simd(sm * 4096.0f, lane) * rsc * svh`.
/// Restoring `rsc` AFTER normalized H128 prevents unnormalized FP32 butterfly overflow on huge scales (R2-M1).
fn epilogue_f32(raw_sm: &[f32], rsc: f32, svh: &[f32], scale_before_h128: bool) -> Vec<f32> {
    let mut v = [[0f32; 4]; 32];
    for (lane, e) in v.iter_mut().enumerate() {
        for (j, s) in e.iter_mut().enumerate() {
            let sm = raw_sm[lane + 32 * j];
            *s = if scale_before_h128 {
                (sm * rsc) * 4096.0
            } else {
                sm * 4096.0
            };
        }
    }
    h128_f32(&mut v);
    let mut y = vec![0f32; 128];
    for (lane, e) in v.iter().enumerate() {
        for (j, s) in e.iter().enumerate() {
            let scaled = if scale_before_h128 { *s } else { *s * rsc };
            y[lane + 32 * j] = scaled * svh[lane + 32 * j];
        }
    }
    y
}

/// One output row: `w_u` = unscaled FP16 codebook weights `[128][K]` (true weight = 4096 * w_u).
/// `mode`: 0 = FP64 reference, 1 = Wave 2 (FP32 pre-scaled prep + FP16 inputs + FP32 accum, `H128(acc * 4096) * sc * svh`),
/// 2 = baseline blind FP16 cast of the unscaled rotation.
fn gemm_row(x: &[f32], suh: &[f32], w_u: &[f32], svh: &[f32], mode: u8) -> Vec<f64> {
    let k = x.len();
    let dot = |xh: &[f32], c: usize| -> f32 { (0..k).map(|i| xh[i] * w_u[c * k + i]).sum() };
    match mode {
        0 => {
            let rot = rotate_row(x, suh);
            let acc: Vec<f64> = (0..128)
                .map(|c| (0..k).map(|i| rot[i] * w_u[c * k + i] as f64).sum::<f64>() * 4096.0)
                .collect();
            epilogue(&acc, svh)
        }
        1 => {
            let (xh, sc) = prep_row_f32(x, suh);
            let raw_sm: Vec<f32> = (0..128).map(|c| dot(&xh, c)).collect();
            epilogue_f32(&raw_sm, sc, svh, false)
                .into_iter()
                .map(f64::from)
                .collect()
        }
        _ => {
            let xh: Vec<f32> = rotate_row(x, suh)
                .iter()
                .map(|&v| f16_round(v as f32))
                .collect();
            let acc: Vec<f64> = (0..128).map(|c| dot(&xh, c) as f64 * 4096.0).collect();
            epilogue(&acc, svh)
        }
    }
}

fn rel_err(y: &[f64], r: &[f64]) -> f64 {
    let scale = r.iter().fold(0f64, |m, v| m.max(v.abs()));
    let err = y.iter().zip(r).fold(0f64, |m, (a, b)| m.max((a - b).abs()));
    if scale == 0.0 {
        err
    } else {
        err / scale
    }
}

#[test]
fn wave2_fp16_prescale_gemm_matches_fp64_reference_incl_1e5_inputs() {
    let k = 256usize;
    let w_u: Vec<f32> = (0..128 * k)
        .map(|i| f16_round(((i * 7919 % 1000) as f32 / 250.0 - 2.0) / 4096.0))
        .collect();
    let suh: Vec<f32> = (0..k)
        .map(|i| if i % 3 == 0 { -1.0 } else { 1.0 })
        .collect();
    let svh: Vec<f32> = (0..128)
        .map(|c| f16_round(0.5 + (c % 7) as f32 * 0.125))
        .collect();
    let normal: Vec<f32> = (0..k)
        .map(|i| ((i * 37) as f32 * 0.01).sin() * 3.0)
        .collect();
    let mut spike = normal.clone();
    spike[17] = 100_000.0;
    let block: Vec<f32> = (0..k).map(|i| 100_000.0 * suh[i]).collect();
    let zeros = vec![0f32; k];
    for (name, x) in [
        ("normal", &normal),
        ("spike", &spike),
        ("block", &block),
        ("zeros", &zeros),
    ] {
        let r = gemm_row(x, &suh, &w_u, &svh, 0);
        let y = gemm_row(x, &suh, &w_u, &svh, 1);
        assert!(
            y.iter().all(|v| v.is_finite()),
            "{name}: Wave 2 path produced NaN/inf"
        );
        let e = rel_err(&y, &r);
        eprintln!("wave2 fp16 row-scale GEMM {name}: rel err {e:.3e}");
        assert!(e < 1e-3, "{name}: rel err {e:.3e}");
        if name == "zeros" {
            assert!(y.iter().all(|&v| v == 0.0));
        }
    }
    // The blind FP16 cast of the baseline pre-rotation overflows on the aligned 1e5 block (motivates the scale).
    let blind = gemm_row(&block, &suh, &w_u, &svh, 2);
    assert!(blind.iter().any(|v| !v.is_finite()));
}

#[test]
fn wave2_moe_slot_gather_matches_reference_per_expert() {
    // Two experts with distinct suh / weights; slots gather token rows `slot / topk` like `k_stq_moe_h128_pre_gu`.
    let (k, topk) = (128usize, 2usize);
    let tokens: Vec<Vec<f32>> = (0..3)
        .map(|t| {
            (0..k)
                .map(|i| {
                    ((t * 31 + i * 17) as f32 * 0.02).cos() * if t == 1 { 50_000.0 } else { 2.0 }
                })
                .collect()
        })
        .collect();
    let experts: Vec<(Vec<f32>, Vec<f32>)> = (0..2)
        .map(|e| {
            let suh = (0..k)
                .map(|i| if (i + e) % 2 == 0 { 0.75 } else { -1.25 })
                .collect();
            let w = (0..128 * k)
                .map(|i| f16_round((((i + 13 * e) * 104_729 % 997) as f32 / 249.0 - 2.0) / 4096.0))
                .collect();
            (suh, w)
        })
        .collect();
    let svh: Vec<f32> = vec![1.0; 128];
    let eid = [0usize, 1, 1, 0, 0, 1];
    for (slot, &e) in eid.iter().enumerate() {
        let x = &tokens[slot / topk];
        let (suh, w) = &experts[e];
        let r = gemm_row(x, suh, w, &svh, 0);
        let y = gemm_row(x, suh, w, &svh, 1);
        assert!(y.iter().all(|v| v.is_finite()));
        let err = rel_err(&y, &r);
        assert!(err < 1e-3, "slot {slot}: rel err {err:.3e}");
    }
}

fn wave2_test_suh(k: usize) -> Vec<f32> {
    (0..k)
        .map(|i| if i % 3 == 0 { -1.0 } else { 1.0 })
        .collect()
}

#[test]
fn wave2_prep_prescale_survives_aligned_1e37_rows_in_fp32() {
    // 128 aligned 1e37 inputs (suh = 1): the unnormalized FP32 butterfly of the RAW row overflows (128e37 > FLT_MAX),
    // while the pre-scaled prep keeps every intermediate <= 131072 and reconstructs the ~1.13e38 coefficient.
    let x = vec![1e37f32; 128];
    let suh = vec![1f32; 128];
    let mut raw = [[1e37f32; 4]; 32];
    h128_f32(&mut raw);
    assert!(
        raw.iter().flatten().any(|v| !v.is_finite()),
        "raw FP32 butterfly must overflow"
    );
    let (xh, sc) = prep_row_f32(&x, &suh);
    assert!(sc.is_finite() && xh.iter().all(|v| v.is_finite()));
    assert!(
        xh.iter().all(|v| v.abs() <= 11_586.0),
        "prep output must stay <= 11585"
    );
    let rot = rotate_row(&x, &suh);
    let want = rot.iter().fold(0f64, |m, v| m.max(v.abs()));
    assert!(
        (want - 1.131e38).abs() / want < 1e-3,
        "reference coefficient {want:e}"
    );
    for (i, (&h, &r)) in xh.iter().zip(&rot).enumerate() {
        let got = h as f64 * sc as f64;
        assert!(got.is_finite() && (sc * h).is_finite(), "elem {i}: {got:e}");
        assert!(
            (got - r).abs() <= 1e-3 * want,
            "elem {i}: got {got:e} want {r:e}"
        );
    }
    // FLT_MAX-scale inputs whose product with suh stays finite: still finite scale and outputs.
    let (xh, sc) = prep_row_f32(&vec![f32::MAX; 128], &suh);
    assert!(sc.is_finite() && xh.iter().all(|v| v.is_finite() && v.abs() <= 11_586.0));
}

#[test]
fn wave2_prep_edge_rows_zero_subnormal_spike_nonfinite() {
    let k = 256usize;
    let suh = wave2_test_suh(k);
    // All-zero row: floor scale, exact zeros.
    let (xh, sc) = prep_row_f32(&vec![0f32; k], &suh);
    assert_eq!(sc, SCALE_FLOOR);
    assert!(xh.iter().all(|&v| v == 0.0));
    // Subnormal row: finite, floor scale, reconstruction error bounded by the input magnitude.
    let sub: Vec<f32> = (0..k).map(|i| 1e-40 * (1 + i % 5) as f32).collect();
    assert!(sub.iter().all(|v| v.is_subnormal()));
    let (xh, sc) = prep_row_f32(&sub, &suh);
    assert_eq!(sc, SCALE_FLOOR);
    let rot = rotate_row(&sub, &suh);
    for (&h, &r) in xh.iter().zip(&rot) {
        assert!(h.is_finite() && (h as f64 * sc as f64 - r).abs() <= 1e-36);
    }
    // 1e5 spike: FP16 relative error of the reconstructed rotation stays < 1e-3 of the row absmax.
    let mut spike: Vec<f32> = (0..k)
        .map(|i| ((i * 37) as f32 * 0.01).sin() * 3.0)
        .collect();
    spike[17] = 100_000.0;
    let (xh, sc) = prep_row_f32(&spike, &suh);
    let rot = rotate_row(&spike, &suh);
    let amax = rot.iter().fold(0f64, |m, v| m.max(v.abs()));
    for (&h, &r) in xh.iter().zip(&rot) {
        assert!((h as f64 * sc as f64 - r).abs() <= 1e-3 * amax);
    }
    // NaN / +-Inf rows: deterministic zero inputs + NaN scale (no Inf / Inf, no 0 * Inf inside the prep).
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut row = spike.clone();
        row[200] = bad;
        let (xh, sc) = prep_row_f32(&row, &suh);
        assert!(sc.is_nan(), "{bad}: scale must be the NaN sentinel");
        assert!(xh.iter().all(|&v| v == 0.0), "{bad}: inputs must be zeroed");
    }
    // Finite x whose x * suh product overflows is treated as non-finite (same sentinel).
    let (xh, sc) = prep_row_f32(&vec![f32::MAX; 128], &vec![2.0; 128]);
    assert!(sc.is_nan() && xh.iter().all(|&v| v == 0.0));
}

#[test]
fn wave2_nonfinite_row_propagates_nan_only_through_its_own_outputs() {
    let k = 256usize;
    let suh = wave2_test_suh(k);
    let w_u: Vec<f32> = (0..128 * k)
        .map(|i| f16_round(((i * 7919 % 1000) as f32 / 250.0 - 2.0) / 4096.0))
        .collect();
    let svh = vec![1f32; 128];
    let mut row: Vec<f32> = (0..k).map(|i| (i as f32 * 0.1).cos()).collect();
    let good = gemm_row(&row, &suh, &w_u, &svh, 1);
    assert!(good.iter().all(|v| v.is_finite()));
    row[3] = f32::NAN;
    let bad = gemm_row(&row, &suh, &w_u, &svh, 1);
    assert!(
        bad.iter().all(|v| v.is_nan()),
        "non-finite row -> all-NaN outputs"
    );
}

#[test]
fn wave2_moe_prep_covers_every_tile_row_for_small_d() {
    // The MoE prep kernels run on the D / 128-wide indirect grid; D = 1024 gives only 8 TGs for a 16-slot tile,
    // so each TG must stride rows. Every row 0..tile_len must be prepared exactly once for any D.
    for d in [1024usize, 2048, 4096] {
        let grid_x = d / 128;
        for tile_len in [1usize, 7, 8, 9, 15, 16] {
            let mut hits = vec![0usize; tile_len];
            for tg in 0..grid_x {
                for r in moe_pre_rows(tg, grid_x, tile_len) {
                    hits[r] += 1;
                }
            }
            assert!(
                hits.iter().all(|&h| h == 1),
                "D={d} tile_len={tile_len}: row hits {hits:?}"
            );
        }
    }
    assert_eq!(moe_pre_rows(3, 8, 16), vec![3, 11]);
    let src = crate::stq_kern::stq_msl_for(&crate::model_cfg::ModelCfg::qwen4_35b());
    for name in ["k_stq_moe_h128_pre_gu", "k_stq_moe_h128_pre_dn"] {
        let a = src.find(&format!("kernel void {name}(")).expect(name);
        let body = &src[a..a + src[a..].find("\n}\n").expect("kernel end")];
        assert!(
            body.contains("uint2 tgn [[threadgroups_per_grid]]"),
            "{name}"
        );
        assert!(
            body.contains("for (uint r = tgp.x; r < cnt; r += tgn.x)"),
            "{name}"
        );
        assert!(!body.contains("const uint r = tgp.x;"), "{name}");
        assert!(body.contains("if (cnt == 0u) return;"), "{name}");
    }
}

#[test]
fn wave2_msl_prep_prescales_before_butterfly() {
    let src = crate::stq_kern::stq_msl_for(&crate::model_cfg::ModelCfg::qwen4_35b());
    assert!(src.contains("constant constexpr float STQ_W2_PRE_MAX = 1024.0f;"));
    assert!(src.contains("max(absmax_in / STQ_W2_PRE_MAX, STQ_W2_SC_FLOOR)"));
    assert!(src.contains("select(fabs(v), float4(INFINITY), !isfinite(v))"));
    // Scale is applied to the inputs of `stq_h128_simd`, never to its outputs.
    assert!(src.contains("stq_h128_simd((x4[q] * float4(su4[q])) * inv, lane)"));
    assert!(src.contains(
        "stq_h128_simd(stq_w2_k6_in(x, suh, t, bk, M, x_stride, ksliced, lane) * inv, lane)"
    ));
    assert!(!src.contains("stq_h128_simd(x4[q] * float4(su4[q]), lane)"));
    assert_eq!(src.matches("if (!isfinite(all))").count(), 2);
    // Epilogues restore row_scale AFTER normalized H128 so large scales never overflow the FP32 butterfly (R2-M1).
    assert!(!src.contains("4096.0f * xsc[pass * STQ_W2_XH_ROWS"));
    assert!(!src.contains("* rsc) * 4096.0f;"));
    assert!(!src.contains("* xsc[t]) * 4096.0f;"));
    assert_eq!(src.matches("stq_h128_simd(v, lane) * rsc;").count(), 2);
    assert_eq!(src.matches("stq_h128_simd(v, lane) * xsc[t];").count(), 1);
}

#[test]
fn wave2_fp32_epilogue_post_h128_scale_avoids_2p122_butterfly_overflow() {
    // R2-M1: 128 equal post-fold values of 2^122 (raw_sm = 1/4096, rsc = 2^122, svh = 1).
    // Multiplying by rsc BEFORE H128 overflows the unnormalized sum (2^129 > FLT_MAX) to +inf;
    // multiplying AFTER normalized H128 yields finite sqrt(128) * 2^122 ~= 6.0154264e37.
    let rsc = 2.0f32.powi(122);
    let raw_sm = vec![1.0f32 / 4096.0; 128];
    let svh = vec![1.0f32; 128];
    let old = epilogue_f32(&raw_sm, rsc, &svh, true);
    assert_eq!(
        old[0],
        f32::INFINITY,
        "pre-H128 scale must overflow to +inf (discriminative)"
    );
    let fixed = epilogue_f32(&raw_sm, rsc, &svh, false);
    let ref64 = epilogue(&vec![f64::from(rsc); 128], &svh);
    assert!(fixed.iter().all(|v| v.is_finite()), "post-H128 overflowed");
    let e = rel_err(
        &fixed.iter().map(|&v| f64::from(v)).collect::<Vec<_>>(),
        &ref64,
    );
    assert!(e < 1e-6, "2^122 post-H128 epilogue rel err {e:.3e}");
    assert!(fixed[1..].iter().all(|&v| v == 0.0));
}
