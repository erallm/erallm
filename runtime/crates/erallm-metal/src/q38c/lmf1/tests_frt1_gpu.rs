//! Metal GPU parity tests for Wave 6K-2 fused `k_frt1_scan_obc_keys` and exact deterministic
//! `k_top32_blocks` (including production `V = 248_320` multi-stride `b += 256` coverage).

use super::*;
use crate::model_cfg::ModelCfg;
use metal::*;

/// Exact CPU mirror of MSL `frt1_order_key(float)` (strict total order over IEEE-754 floats; NaN -> 0).
fn cpu_order_key(mut x: f32) -> u32 {
    if x.is_nan() {
        return 0;
    }
    if x == 0.0 {
        x = 0.0;
    }
    let u = x.to_bits();
    let mask = if (u & 0x8000_0000) != 0 {
        0xFFFF_FFFF
    } else {
        0x8000_0000
    };
    (u ^ mask) + 1
}

#[test]
#[ignore = "Metal GPU parity test; run under qrun.sh gpu --"]
fn wave6k2_metal_gpu_frt1_obc_top32_parity_35b_and_125b() {
    let dev = Device::system_default().expect("Metal");
    let opts = CompileOptions::new();
    opts.set_fast_math_enabled(false);
    let q = dev.new_command_queue();
    let sh = MTLResourceOptions::StorageModeShared;
    let mut r = 0xD1B5_4A32_D192_ED03u64;
    let mut nx = || {
        r = r.wrapping_mul(6364136223846793005).wrapping_add(1);
        r >> 16
    };
    let nb = |n: usize| dev.new_buffer((n * 4) as u64, sh);
    let run_lib = |lib: &Library, jobs: &[(&str, &[&Buffer], usize)]| {
        let cb = q.new_command_buffer();
        let e = cb.new_compute_command_encoder();
        for &(kn, bufs, tgs) in jobs {
            let f = lib.get_function(kn, None).unwrap();
            let p = dev.new_compute_pipeline_state_with_function(&f).unwrap();
            e.set_compute_pipeline_state(&p);
            for (i, b) in bufs.iter().enumerate() {
                e.set_buffer(i as u64, Some(b), 0);
            }
            e.dispatch_thread_groups(MTLSize::new(tgs as u64, 1, 1), MTLSize::new(256, 1, 1));
        }
        e.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);
    };

    for cfg in [ModelCfg::qwen4_35b(), ModelCfg::qwen38_125b()] {
        let (d, v) = (cfg.d, 8192usize);
        let nblks = v / 128;
        let lib = dev
            .new_library_with_source(&lmh_frt1_msl_for(d, v), &opts)
            .unwrap();
        let p4: Vec<u32> = (0..(d / 128) * v * 4).map(|_| nx() as u32).collect();
        let sc: Vec<u16> = (0..(d / 128) * v)
            .map(|_| crate::stq::f32_to_f16(0.2 + (nx() % 100) as f32 / 100.0))
            .collect();
        let xh: Vec<f32> = (0..d)
            .map(|_| ((nx() % 2001) as f32 / 1000.0 - 1.0) * 0.5)
            .collect();
        let bp = dev.new_buffer_with_data(p4.as_ptr() as _, (p4.len() * 4) as u64, sh);
        let bs = dev.new_buffer_with_data(sc.as_ptr() as _, (sc.len() * 2) as u64, sh);
        let bx = dev.new_buffer_with_data(xh.as_ptr() as _, (xh.len() * 4) as u64, sh);
        let (s0b, s1b, m0, keys, ublk, ia, nb_o) =
            (nb(v), nb(v), nb(nblks), nb(nblks), nb(32), nb(4), nb(4));

        // 1. Fused OBC scan + blk_keys vs FP32 baseline scan + exact CPU sorted top-32 blocks.
        run_lib(
            &lib,
            &[
                ("k_frt1_scan", &[&bp, &bs, &bx, &s0b, &m0], v / 256),
                (
                    "k_frt1_scan_obc_keys",
                    &[&bp, &bs, &bx, &s1b, &keys],
                    v / 256,
                ),
                ("k_top32_blocks", &[&keys, &ublk, &ia, &nb_o], 1),
            ],
        );
        let s0 = unsafe { std::slice::from_raw_parts(s0b.contents() as *const f32, v) };
        let s1 = unsafe { std::slice::from_raw_parts(s1b.contents() as *const f32, v) };
        let (mag, err) = s0.iter().zip(s1).fold((0f32, 0f32), |(m, e), (&a, &b)| {
            (m.max(a.abs()), e.max((a - b).abs()))
        });
        assert!(err / mag < 2e-3, "d={d} obc rel={:.3e}", err / mag);
        let got = unsafe { std::slice::from_raw_parts(ublk.contents() as *const u32, 32) };
        let mut exp: Vec<(usize, f32)> = (0..nblks)
            .map(|b| {
                let mx = s1[b * 128..(b + 1) * 128]
                    .iter()
                    .copied()
                    .fold(f32::NEG_INFINITY, f32::max);
                (b, mx)
            })
            .collect();
        exp.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let want: Vec<u32> = exp.iter().take(32).map(|&(b, _)| b as u32).collect();
        assert_eq!(got, &want[..], "d={d} exact top-32 blocks mismatch");
        let n_out = unsafe { *(nb_o.contents() as *const u32) };
        let ia_out = unsafe { std::slice::from_raw_parts(ia.contents() as *const u32, 3) };
        assert_eq!((n_out, ia_out), (32, [32, 1, 1].as_slice()));

        // 2. End-to-end fused `k_frt1_scan_obc_keys` with injected +Inf / NaN / -Inf half scales.
        let mut sc_inf = sc.clone();
        let pos_p4 = vec![0xFFFF_FFFFu32; (d / 128) * v * 4];
        let pos_xh = vec![0.25f32; d];
        sc_inf[17 * 128] = 0x7c00; // +Inf in block 17 -> must rank first
        sc_inf[5 * 128..(6 * 128)].fill(0x7e00); // all-NaN in block 5 -> must rank last
        sc_inf[3 * 128..(4 * 128)].fill(0xfc00); // all -Inf in block 3 -> below finite
        let bp_p = dev.new_buffer_with_data(pos_p4.as_ptr() as _, (pos_p4.len() * 4) as u64, sh);
        let bs_i = dev.new_buffer_with_data(sc_inf.as_ptr() as _, (sc_inf.len() * 2) as u64, sh);
        let bx_p = dev.new_buffer_with_data(pos_xh.as_ptr() as _, (pos_xh.len() * 4) as u64, sh);
        run_lib(
            &lib,
            &[
                (
                    "k_frt1_scan_obc_keys",
                    &[&bp_p, &bs_i, &bx_p, &s1b, &keys],
                    v / 256,
                ),
                ("k_top32_blocks", &[&keys, &ublk, &ia, &nb_o], 1),
            ],
        );
        let gi = unsafe { std::slice::from_raw_parts(ublk.contents() as *const u32, 32) };
        assert_eq!(gi[0], 17, "d={d} +Inf block from OBC scan must rank first");
        assert!(
            !gi.contains(&5) && !gi.contains(&3),
            "d={d} all-NaN/-Inf blocks must rank below finite"
        );
    }

    // 3. Production vocab V = 248_320 (N_BLKS = 1_940 -> 8 stride iterations of `b += 256`):
    //    33 tight-band high scores across stride boundaries + +Inf at last block 1939 + NaN + ties.
    let cfg = ModelCfg::qwen4_35b();
    let nblks_prod = cfg.vocab / 128;
    assert_eq!(nblks_prod, 1940);
    let prod_lib = dev
        .new_library_with_source(&lmh_frt1_msl_for(cfg.d, cfg.vocab), &opts)
        .unwrap();
    let mut prod_keys = vec![cpu_order_key(-10.0); nblks_prod];
    let stride_blks: Vec<usize> = [
        0usize, 1, 255, 256, 257, 511, 512, 767, 768, 1023, 1024, 1279, 1280, 1535, 1536, 1791,
        1792, 1900, 1901, 1902, 1903, 1904, 1905, 1906, 1907, 1908, 1909, 1910, 1911, 1912, 1913,
        1914, 1938,
    ]
    .to_vec();
    assert_eq!(stride_blks.len(), 33);
    for (rank, &b) in stride_blks.iter().enumerate() {
        prod_keys[b] = cpu_order_key(100.0 + (rank as f32 + 1.0) * 1e-4);
    }
    prod_keys[1939] = cpu_order_key(f32::INFINITY); // last block in 8th stride iteration
    prod_keys[10] = cpu_order_key(f32::NAN);
    prod_keys[20] = cpu_order_key(f32::NEG_INFINITY);
    let bpk = dev.new_buffer_with_data(prod_keys.as_ptr() as _, (nblks_prod * 4) as u64, sh);
    let (ub1, ub2, ia, nb_o) = (nb(32), nb(32), nb(4), nb(4));
    run_lib(
        &prod_lib,
        &[
            ("k_top32_blocks", &[&bpk, &ub1, &ia, &nb_o], 1),
            ("k_top32_blocks", &[&bpk, &ub2, &ia, &nb_o], 1),
        ],
    );
    let g1 = unsafe { std::slice::from_raw_parts(ub1.contents() as *const u32, 32) };
    let g2 = unsafe { std::slice::from_raw_parts(ub2.contents() as *const u32, 32) };
    let want_prod: Vec<u32> = std::iter::once(1939u32)
        .chain(stride_blks[2..].iter().rev().map(|&b| b as u32))
        .collect();
    assert_eq!(g1, g2, "production V=248320 top-32 non-deterministic");
    assert_eq!(
        g1,
        &want_prod[..],
        "production V=248320 multi-stride top-32 mismatch"
    );

    // Equal-score tie across stride iterations (block 1700 vs block 300 vs block 1939): lowest ID wins.
    let mut tie_keys = vec![cpu_order_key(-1.0); nblks_prod];
    for &b in &[1939usize, 1700, 300] {
        tie_keys[b] = cpu_order_key(5.0);
    }
    tie_keys[0] = cpu_order_key(f32::NAN);
    let btk = dev.new_buffer_with_data(tie_keys.as_ptr() as _, (nblks_prod * 4) as u64, sh);
    run_lib(
        &prod_lib,
        &[("k_top32_blocks", &[&btk, &ub1, &ia, &nb_o], 1)],
    );
    let gt = unsafe { std::slice::from_raw_parts(ub1.contents() as *const u32, 32) };
    assert_eq!(
        &gt[..3],
        &[300, 1700, 1939],
        "cross-stride tie-break must pick lowest block IDs"
    );
    assert!(
        !gt.contains(&0),
        "all-NaN block 0 must rank below finite blocks"
    );
}
