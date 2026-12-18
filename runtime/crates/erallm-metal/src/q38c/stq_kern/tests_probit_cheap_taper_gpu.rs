//! Live Metal GPU parity tests for `probit_mode=cheap`, continuous `C^1` cubic Hermite cutoff taper
//! (`probit_taper_lo`), and exact native 9th-expert dispatch telemetry (`Scr::probit_stats`).
use super::*;
use crate::probit::{
    probit_q_tapered, probit_write_ref, probit_write_ref_with, read_stats_buf, reset_stats_buf,
    stats_buf_offset, ProbitMode, ProbitRequest, ProbitSigma, BASE_TOPK, SENTINEL_EID,
};
use metal::*;

const STRIDE: usize = 256 + 64;

struct Rng(u64);
impl Rng {
    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    fn unit(&mut self) -> f32 {
        (self.next_u32() as f32) / (u32::MAX as f32)
    }
}

fn mk_buf<T>(dev: &Device, data: &[T]) -> Buffer {
    let bytes = std::mem::size_of_val(data);
    let b = dev.new_buffer(bytes.max(16) as u64, MTLResourceOptions::StorageModeShared);
    unsafe {
        std::ptr::copy_nonoverlapping(data.as_ptr() as *const u8, b.contents() as *mut u8, bytes)
    };
    b
}

fn zero_buf(dev: &Device, bytes: usize) -> Buffer {
    mk_buf(dev, &vec![0u8; bytes])
}

fn read<T: Copy>(b: &Buffer, n: usize) -> Vec<T> {
    unsafe { std::slice::from_raw_parts(b.contents() as *const T, n).to_vec() }
}

fn pso(dev: &Device, lib: &Library, name: &str) -> ComputePipelineState {
    dev.new_compute_pipeline_state_with_function(&lib.get_function(name, None).unwrap())
        .unwrap()
}

fn run(q: &CommandQueue, f: impl FnOnce(&ComputeCommandEncoderRef)) {
    let cb = q.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    f(enc);
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);
}

struct Libs {
    main: Library,
    w6h: Library,
}

fn compile_libs(dev: &Device, cfg: &ModelCfg) -> Libs {
    let opts = CompileOptions::new();
    opts.set_fast_math_enabled(false);
    Libs {
        main: dev
            .new_library_with_source(&stq_msl_for(cfg), &opts)
            .expect("compile stq.metal"),
        w6h: dev
            .new_library_with_source(&super::wave6h_cfg::library(cfg), &opts)
            .expect("compile wave6h_decode.metal"),
    }
}

fn mk_probit_cfg(sigma: f32, tau: f32, mode: ProbitMode, taper_lo: Option<f32>) -> ModelCfg {
    let req = ProbitRequest {
        sigma: ProbitSigma::Ramp(sigma),
        tau,
        mode,
        taper_lo,
    };
    ModelCfg::qwen4_35b().with_probit(&req).unwrap()
}

/// Deterministic logit rows with well-separated top-8 leaders and exact rank-8/rank-9 gap `gaps[r]`.
fn logit_rows(ne: usize, stride: usize, gaps: &[f32], rng: &mut Rng) -> Vec<f32> {
    let mut rows = vec![-20.0f32; gaps.len() * stride];
    for (r, &gap) in gaps.iter().enumerate() {
        let row = &mut rows[r * stride..r * stride + ne];
        for v in row.iter_mut() {
            *v = -12.0 + rng.unit() * 2.0;
        }
        let mut ids: Vec<usize> = (0..ne).collect();
        for i in 0..9 {
            let j = i + (rng.next_u32() as usize) % (ne - i);
            ids.swap(i, j);
        }
        for (i, &e) in ids.iter().take(8).enumerate() {
            row[e] = 6.0 - 0.3 * i as f32;
        }
        row[ids[8]] = 6.0 - 0.3 * 7.0 - gap;
    }
    rows
}

/// Exact Rust reference matching GPU softmax + `probit_write_ref_with`.
fn ref_from_logits(
    row: &[f32],
    sigma: f32,
    tau: f32,
    mode: ProbitMode,
    taper_lo: Option<f32>,
) -> ([u32; BASE_TOPK + 1], [f32; BASE_TOPK + 1]) {
    let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut p = vec![0.0f32; row.len()];
    let mut z = 0.0f32;
    for (dst, &v) in p.iter_mut().zip(row) {
        let e = (v - mx).exp();
        *dst = e;
        z += e;
    }
    let inv_z = 1.0f32 / z;
    for v in &mut p {
        *v *= inv_z;
    }
    let mut idx: Vec<usize> = (0..row.len()).collect();
    idx.sort_by(|&a, &b| p[b].total_cmp(&p[a]).then(a.cmp(&b)));
    let mut sk = [0u32; BASE_TOPK + 1];
    let mut pk = [0.0f32; BASE_TOPK + 1];
    for k in 0..=BASE_TOPK {
        sk[k] = idx[k] as u32;
        pk[k] = p[idx[k]];
    }
    let delta = (row[idx[BASE_TOPK - 1]] - row[idx[BASE_TOPK]]).max(0.0);
    probit_write_ref_with(&sk, &pk, delta, sigma, tau, mode, taper_lo)
}

fn assert_bits_eq(a: &[f32], b: &[f32], label: &str) {
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert_eq!(x.to_bits(), y.to_bits(), "{label}: ew[{i}] {x} vs {y}");
    }
}

fn route_pf_stats(
    dev: &Device,
    q: &CommandQueue,
    lib: &Libs,
    topk: usize,
    rs: &[f32],
    mt: usize,
    sigma_bits: u32,
    b_stats: &Buffer,
    stats_off: u64,
) -> (Vec<u32>, Vec<f32>) {
    let b_rs = mk_buf(dev, rs);
    let b_eid = zero_buf(dev, mt * topk * 4);
    let b_ew = zero_buf(dev, mt * topk * 4);
    let ps = pso(dev, &lib.main, "k_rtr_topk_pf");
    run(q, |e| {
        e.set_compute_pipeline_state(&ps);
        for (i, b) in [&b_rs, &b_eid, &b_ew].iter().enumerate() {
            e.set_buffer(i as u64, Some(b), 0);
        }
        let cfg = [STRIDE as u32, mt as u32, 0u32, sigma_bits];
        e.set_bytes(3, 16, cfg.as_ptr() as *const _);
        if topk > BASE_TOPK {
            e.set_buffer(4, Some(b_stats), stats_off);
        }
        e.dispatch_thread_groups(MTLSize::new(mt as u64, 1, 1), MTLSize::new(256, 1, 1));
    });
    (read(&b_eid, mt * topk), read(&b_ew, mt * topk))
}

fn route_w6h_stats(
    dev: &Device,
    q: &CommandQueue,
    lib: &Libs,
    topk: usize,
    rs: &[f32],
    mt: usize,
    sigma_bits: u32,
    b_stats: &Buffer,
    stats_off: u64,
) -> (Vec<u32>, Vec<f32>) {
    let b_rs = mk_buf(dev, rs);
    let b_eid = zero_buf(dev, mt * topk * 4);
    let b_ew = zero_buf(dev, mt * topk * 4);
    let b_ctl = mk_buf(dev, &[0u32; 8]);
    let ps = pso(dev, &lib.w6h, "k_rtr_topk_w6h");
    run(q, |e| {
        e.set_compute_pipeline_state(&ps);
        for (i, b) in [&b_rs, &b_eid, &b_ew, &b_ctl].iter().enumerate() {
            e.set_buffer(i as u64, Some(b), 0);
        }
        let cfg = [STRIDE as u32, 0u32, mt as u32, sigma_bits];
        e.set_bytes(4, 16, cfg.as_ptr() as *const _);
        if topk > BASE_TOPK {
            e.set_buffer(5, Some(b_stats), stats_off);
        }
        e.dispatch_thread_groups(MTLSize::new(mt as u64, 1, 1), MTLSize::new(256, 1, 1));
    });
    (read(&b_eid, mt * topk), read(&b_ew, mt * topk))
}

#[test]
#[ignore = "Metal GPU parity test; run under qrun.sh gpu --"]
fn probit_mode_cheap_matches_rust_reference_pf_w6h_and_m1() {
    let dev = Device::system_default().expect("Metal device");
    let q = dev.new_command_queue();
    let hard_cfg = ModelCfg::qwen4_35b();
    let ref_cfg = mk_probit_cfg(1.0, 2.0, ProbitMode::Ref, None);
    let cheap_cfg = mk_probit_cfg(1.0, 2.0, ProbitMode::Cheap, None);
    let (hard_l, ref_l, cheap_l) = (
        compile_libs(&dev, &hard_cfg),
        compile_libs(&dev, &ref_cfg),
        compile_libs(&dev, &cheap_cfg),
    );
    let gaps = [0.0f32, 0.25, 0.5, 1.0, 1.5, 1.99, 2.0, 4.0];
    let mut rng = Rng(0xC0DE_2026);
    let rows = logit_rows(hard_cfg.ne, STRIDE, &gaps, &mut rng);
    let mt = gaps.len();
    let b_stats = zero_buf(&dev, 32);

    let (hard_id, hard_w) = route_pf_stats(&dev, &q, &hard_l, 8, &rows, mt, 0, &b_stats, 0);
    let (ref_id, ref_w) = route_pf_stats(
        &dev,
        &q,
        &ref_l,
        9,
        &rows,
        mt,
        1.0f32.to_bits(),
        &b_stats,
        0,
    );
    let (pf_id, pf_w) = route_pf_stats(
        &dev,
        &q,
        &cheap_l,
        9,
        &rows,
        mt,
        1.0f32.to_bits(),
        &b_stats,
        0,
    );
    let (w6_id, w6_w) = route_w6h_stats(
        &dev,
        &q,
        &cheap_l,
        9,
        &rows,
        mt,
        1.0f32.to_bits(),
        &b_stats,
        0,
    );
    assert_eq!(pf_id, w6_id, "cheap pf vs w6h eid");
    assert_bits_eq(&pf_w, &w6_w, "cheap pf vs w6h ew");

    let mut max_err_ref = 0.0f32;
    let mut max_err_cheap = 0.0f32;
    for (r, &gap) in gaps.iter().enumerate() {
        let row = &rows[r * STRIDE..r * STRIDE + hard_cfg.ne];
        let (re_id, re_w) = ref_from_logits(row, 1.0, 2.0, ProbitMode::Ref, None);
        let (ch_id, ch_w) = ref_from_logits(row, 1.0, 2.0, ProbitMode::Cheap, None);
        assert_eq!(&ref_id[r * 9..r * 9 + 9], &re_id[..], "ref row {r} eid");
        assert_eq!(&pf_id[r * 9..r * 9 + 9], &ch_id[..], "cheap row {r} eid");
        // Verify default (Ref, None) matches v0.1.5 `probit_write_ref` bit-for-bit on the same softmax inputs.
        let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let z: f32 = row.iter().map(|&v| (v - mx).exp()).sum();
        let inv_z = 1.0f32 / z;
        let mut idx: Vec<usize> = (0..row.len()).collect();
        let p: Vec<f32> = row.iter().map(|&v| (v - mx).exp() * inv_z).collect();
        idx.sort_by(|&a, &b| p[b].total_cmp(&p[a]).then(a.cmp(&b)));
        let mut sk = [0u32; 9];
        let mut pk = [0.0f32; 9];
        for k in 0..9 {
            sk[k] = idx[k] as u32;
            pk[k] = p[idx[k]];
        }
        let delta = (row[idx[7]] - row[idx[8]]).max(0.0);
        let (v015_id, v015_w) = probit_write_ref(&sk, &pk, delta, 1.0, 2.0);
        assert_eq!(re_id, v015_id);
        for k in 0..9 {
            assert_eq!(re_w[k].to_bits(), v015_w[k].to_bits());
        }
        let sum_c: f32 = pf_w[r * 9..r * 9 + 9].iter().sum();
        assert!((sum_c - 1.0).abs() < 1e-6, "cheap row {r} sum={sum_c}");
        for k in 0..9 {
            max_err_ref = max_err_ref.max((ref_w[r * 9 + k] - re_w[k]).abs());
            max_err_cheap = max_err_cheap.max((pf_w[r * 9 + k] - ch_w[k]).abs());
        }
        // Single-denominator invariant: top-7 weights equal baseline hard top-8 bit-for-bit,
        // and slot 7 + slot 8 split w_8^(0) by (q, 1-q).
        for k in 0..7 {
            assert_eq!(
                pf_w[r * 9 + k].to_bits(),
                hard_w[r * 8 + k].to_bits(),
                "cheap row {r} top-7 slot {k}: {} vs hard {}",
                pf_w[r * 9 + k],
                hard_w[r * 8 + k]
            );
        }
        if gap < 2.0 {
            let qv = probit_q_tapered(gap, 1.0, 2.0, None);
            let wk0 = hard_w[r * 8 + 7];
            assert!((pf_w[r * 9 + 7] - qv * wk0).abs() < 1e-6);
            assert!((pf_w[r * 9 + 8] - (1.0 - qv) * wk0).abs() < 1e-6);
            assert_ne!(pf_id[r * 9 + 8], SENTINEL_EID);
        } else {
            assert_eq!(&pf_id[r * 9..r * 9 + 8], &hard_id[r * 8..r * 8 + 8]);
            assert_bits_eq(
                &pf_w[r * 9..r * 9 + 8],
                &hard_w[r * 8..r * 8 + 8],
                &format!("cheap oob row {r}"),
            );
            assert_eq!(pf_id[r * 9 + 8], SENTINEL_EID);
            assert_eq!(pf_w[r * 9 + 8].to_bits(), 0);
        }
    }
    assert!(max_err_ref < 1e-6, "ref max_err={max_err_ref}");
    assert!(max_err_cheap < 1e-6, "cheap max_err={max_err_cheap}");

    // Decode k_rtr_bf16_topk_m1 bit-exact vs k_rtr_topk_pf under cheap mode.
    let (d, ne) = (cheap_cfg.d, cheap_cfg.ne);
    let w: Vec<u16> = (0..ne * d)
        .map(|_| ((rng.next_u32() & 0x00FF) | 0x3D00) as u16)
        .collect();
    let x: Vec<f32> = (0..d).map(|_| rng.unit() - 0.5).collect();
    let (b_w, b_x, b_rs) = (
        mk_buf(&dev, &w),
        mk_buf(&dev, &x),
        zero_buf(&dev, STRIDE * 4),
    );
    let (b_eid, b_ew) = (zero_buf(&dev, 9 * 4), zero_buf(&dev, 9 * 4));
    let (b_ctr, b_ctl) = (mk_buf(&dev, &[0u32; 4]), mk_buf(&dev, &[0u32; 8]));
    let ps_m1 = pso(&dev, &cheap_l.main, "k_rtr_bf16_topk_m1");
    run(&q, |e| {
        e.set_compute_pipeline_state(&ps_m1);
        for (i, b) in [&b_w, &b_x, &b_rs, &b_eid, &b_ew, &b_ctr, &b_ctl]
            .iter()
            .enumerate()
        {
            e.set_buffer(i as u64, Some(b), 0);
        }
        let cfg = [STRIDE as u32, 0u32, 0u32, 1.0f32.to_bits()];
        e.set_bytes(7, 16, cfg.as_ptr() as *const _);
        e.set_buffer(8, Some(&b_stats), 0);
        e.dispatch_thread_groups(
            MTLSize::new(cheap_cfg.rtr_tgs() as u64, 1, 1),
            MTLSize::new(256, 1, 1),
        );
    });
    let rs_m1: Vec<f32> = read(&b_rs, STRIDE);
    let (m1_id, m1_w): (Vec<u32>, Vec<f32>) = (read(&b_eid, 9), read(&b_ew, 9));
    let (pf1_id, pf1_w) = route_pf_stats(
        &dev,
        &q,
        &cheap_l,
        9,
        &rs_m1,
        1,
        1.0f32.to_bits(),
        &b_stats,
        0,
    );
    assert_eq!(m1_id, pf1_id, "cheap m1 vs pf eid");
    assert_bits_eq(&m1_w, &pf1_w, "cheap m1 vs pf ew");
    eprintln!(
        "probit cheap GPU parity: max_err_ref={max_err_ref:.2e}, max_err_cheap={max_err_cheap:.2e}, pf==w6h==m1"
    );
}

#[test]
#[ignore = "Metal GPU parity test; run under qrun.sh gpu --"]
fn probit_c1_hermite_taper_matches_rust_reference_ref_and_cheap() {
    let dev = Device::system_default().expect("Metal device");
    let q = dev.new_command_queue();
    let gaps = [0.0f32, 0.5, 0.99, 1.0, 1.25, 1.5, 1.75, 1.99, 2.0, 3.5];
    let mt = gaps.len();
    let mut rng = Rng(0x7A9E_4117);
    let rows = logit_rows(ModelCfg::qwen4_35b().ne, STRIDE, &gaps, &mut rng);
    let b_stats = zero_buf(&dev, 32);

    for mode in [ProbitMode::Ref, ProbitMode::Cheap] {
        let untapered_l = compile_libs(&dev, &mk_probit_cfg(1.0, 2.0, mode, None));
        let tapered_l = compile_libs(&dev, &mk_probit_cfg(1.0, 2.0, mode, Some(1.0)));
        let (un_id, un_w) = route_pf_stats(
            &dev,
            &q,
            &untapered_l,
            9,
            &rows,
            mt,
            1.0f32.to_bits(),
            &b_stats,
            0,
        );
        let (pf_id, pf_w) = route_pf_stats(
            &dev,
            &q,
            &tapered_l,
            9,
            &rows,
            mt,
            1.0f32.to_bits(),
            &b_stats,
            0,
        );
        let (w6_id, w6_w) = route_w6h_stats(
            &dev,
            &q,
            &tapered_l,
            9,
            &rows,
            mt,
            1.0f32.to_bits(),
            &b_stats,
            0,
        );
        assert_eq!(pf_id, w6_id, "{mode:?} taper pf vs w6h eid");
        assert_bits_eq(&pf_w, &w6_w, &format!("{mode:?} taper pf vs w6h ew"));

        let mut max_err = 0.0f32;
        for (r, &gap) in gaps.iter().enumerate() {
            let row = &rows[r * STRIDE..r * STRIDE + 256];
            let (ref_id, ref_w) = ref_from_logits(row, 1.0, 2.0, mode, Some(1.0));
            assert_eq!(
                &pf_id[r * 9..r * 9 + 9],
                &ref_id[..],
                "{mode:?} taper row {r} eid"
            );
            let sum: f32 = pf_w[r * 9..r * 9 + 9].iter().sum();
            assert!((sum - 1.0).abs() < 1e-6, "{mode:?} row {r} sum={sum}");
            for k in 0..9 {
                max_err = max_err.max((pf_w[r * 9 + k] - ref_w[k]).abs());
            }
            if gap <= 1.0 {
                // Below and at tau_0 = 1.0: bit-exact match with untapered probit.
                assert_eq!(&pf_id[r * 9..r * 9 + 9], &un_id[r * 9..r * 9 + 9]);
                assert_bits_eq(
                    &pf_w[r * 9..r * 9 + 9],
                    &un_w[r * 9..r * 9 + 9],
                    &format!("{mode:?} u<=tau_0 row {r}"),
                );
            } else if gap < 2.0 {
                // Inside (tau_0, tau): live 9th slot strictly attenuated toward 0.
                assert_ne!(pf_id[r * 9 + 8], SENTINEL_EID);
                assert!(pf_w[r * 9 + 8] > 0.0 && pf_w[r * 9 + 8] < un_w[r * 9 + 8]);
            } else {
                // At/above tau = 2.0: exact dead-slot sentinel and zero weight.
                assert_eq!(pf_id[r * 9 + 8], SENTINEL_EID);
                assert_eq!(pf_w[r * 9 + 8].to_bits(), 0);
            }
        }
        assert!(max_err < 1e-6, "{mode:?} taper max_err={max_err}");
        eprintln!("probit C1 taper GPU parity ({mode:?}): max_err={max_err:.2e}, pf==w6h");
    }
}

#[test]
#[ignore = "Metal GPU parity test; run under qrun.sh gpu --"]
fn probit_native_dispatch_counter_exact_across_routers_and_trunk_mtp() {
    let dev = Device::system_default().expect("Metal device");
    let q = dev.new_command_queue();
    let cfg = mk_probit_cfg(1.0, 2.0, ProbitMode::Cheap, Some(1.0));
    let lib = compile_libs(&dev, &cfg);
    let mut rng = Rng(0x57A7_5001);
    // 6 rows: 3 in-band live (0.0, 0.5, 1.5), 3 out-of-band dead (2.0, 2.5, 4.0).
    let gaps = [0.0f32, 0.5, 1.5, 2.0, 2.5, 4.0];
    let rows = logit_rows(cfg.ne, STRIDE, &gaps, &mut rng);
    let b_stats = zero_buf(&dev, 32);

    // 1. k_rtr_topk_pf: +3 extra / +6 total.
    let (pf_id, _) = route_pf_stats(&dev, &q, &lib, 9, &rows, 6, 1.0f32.to_bits(), &b_stats, 0);
    let pf_live = (0..6).filter(|&r| pf_id[r * 9 + 8] != SENTINEL_EID).count() as u64;
    assert_eq!(pf_live, 3);
    let s1 = read_stats_buf(&b_stats);
    assert_eq!((s1.extra_dispatches, s1.total_token_layers), (3, 6));
    assert!((s1.k_eff() - 8.5).abs() < 1e-12);

    // 2. k_rtr_topk_pf with sigma=0: +0 extra / +6 total -> cumulative (3, 12).
    let _ = route_pf_stats(&dev, &q, &lib, 9, &rows, 6, 0, &b_stats, 0);
    let s2 = read_stats_buf(&b_stats);
    assert_eq!((s2.extra_dispatches, s2.total_token_layers), (3, 12));

    // 3. k_rtr_topk_w6h: +3 extra / +6 total -> cumulative (6, 18).
    let _ = route_w6h_stats(&dev, &q, &lib, 9, &rows, 6, 1.0f32.to_bits(), &b_stats, 0);
    let s3 = read_stats_buf(&b_stats);
    assert_eq!((s3.extra_dispatches, s3.total_token_layers), (6, 18));

    // 4. Co-scheduled k_stq_k6_shgu_sk_w6h_m1 (cfg.w = 1, nblk = 0 -> TG 0 runs w6h_rtr_topk_body on row 0):
    //    row 0 has gap=0.0 (live) -> +1 extra / +1 total -> cumulative (7, 19).
    let b_dummy = zero_buf(&dev, 64);
    let b_rs = mk_buf(&dev, &rows);
    let (b_eid, b_ew) = (zero_buf(&dev, 9 * 4), zero_buf(&dev, 9 * 4));
    let b_ctl = mk_buf(&dev, &[0u32; 8]);
    let ps_shgu = pso(&dev, &lib.w6h, "k_stq_k6_shgu_sk_w6h_m1");
    run(&q, |e| {
        e.set_compute_pipeline_state(&ps_shgu);
        for (i, b) in [
            &b_dummy, &b_dummy, &b_dummy, &b_dummy, &b_dummy, &b_dummy, &b_ctl, &b_rs, &b_eid,
            &b_ew,
        ]
        .iter()
        .enumerate()
        {
            e.set_buffer(i as u64, Some(b), 0);
        }
        let cfg_sk = [1u32, 0u32, 0u32, 1u32];
        let cfg_rtr = [STRIDE as u32, 0u32, 1u32, 1.0f32.to_bits()];
        e.set_bytes(10, 16, cfg_sk.as_ptr() as *const _);
        e.set_bytes(11, 16, cfg_rtr.as_ptr() as *const _);
        e.set_buffer(12, Some(&b_stats), 0);
        e.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(256, 1, 1));
    });
    let s4 = read_stats_buf(&b_stats);
    assert_eq!((s4.extra_dispatches, s4.total_token_layers), (7, 19));

    // 5. MTP offset isolation: layer_idx = nl (40) writes at byte offset 16 and leaves trunk [0..16) untouched.
    let mtp_off = stats_buf_offset(cfg.nl, cfg.nl);
    assert_eq!(mtp_off, 16);
    let _ = route_pf_stats(&dev, &q, &lib, 9, &rows, 6, 0, &b_stats, mtp_off);
    let s5 = read_stats_buf(&b_stats);
    assert_eq!((s5.extra_dispatches, s5.total_token_layers), (7, 19));
    let raw_words: Vec<u32> = read(&b_stats, 8);
    assert_eq!(
        (raw_words[4], raw_words[5]),
        (0, 6),
        "MTP slot must record 6"
    );

    // 6. k_rtr_bf16_topk_m32 (mt = 2): counts exact live rows matching eid[8] != SENTINEL_EID.
    let (d, ne) = (cfg.d, cfg.ne);
    let w: Vec<u16> = (0..ne * d)
        .map(|_| ((rng.next_u32() & 0x00FF) | 0x3D00) as u16)
        .collect();
    let x2: Vec<f32> = (0..2 * d).map(|_| rng.unit() - 0.5).collect();
    let (b_w, b_x2, b_rs2) = (
        mk_buf(&dev, &w),
        mk_buf(&dev, &x2),
        zero_buf(&dev, 2 * STRIDE * 4),
    );
    let (b_eid2, b_ew2, b_ctr) = (
        zero_buf(&dev, 2 * 9 * 4),
        zero_buf(&dev, 2 * 9 * 4),
        mk_buf(&dev, &[0u32; 4]),
    );
    let ps_m32 = pso(&dev, &lib.main, "k_rtr_bf16_topk_m32");
    run(&q, |e| {
        e.set_compute_pipeline_state(&ps_m32);
        for (i, b) in [&b_w, &b_x2, &b_rs2, &b_eid2, &b_ew2, &b_ctr]
            .iter()
            .enumerate()
        {
            e.set_buffer(i as u64, Some(b), 0);
        }
        let cfg_r = [STRIDE as u32, 2u32, 0u32, 1.0f32.to_bits()];
        e.set_bytes(6, 16, cfg_r.as_ptr() as *const _);
        e.set_buffer(7, Some(&b_stats), 0);
        e.dispatch_thread_groups(
            MTLSize::new(cfg.rtr_tgs() as u64, 1, 1),
            MTLSize::new(256, 1, 1),
        );
    });
    let eid2: Vec<u32> = read(&b_eid2, 2 * 9);
    let m32_live = (0..2).filter(|&r| eid2[r * 9 + 8] != SENTINEL_EID).count() as u64;
    let s6 = read_stats_buf(&b_stats);
    assert_eq!(
        (s6.extra_dispatches, s6.total_token_layers),
        (7 + m32_live, 21)
    );

    // 7. Reset zeroes both trunk and MTP counter slots.
    reset_stats_buf(&b_stats);
    let s_zero = read_stats_buf(&b_stats);
    assert_eq!((s_zero.extra_dispatches, s_zero.total_token_layers), (0, 0));
    assert_eq!(read::<u32>(&b_stats, 8), vec![0u32; 8]);
    eprintln!(
        "probit dispatch counter GPU parity: exact across pf/w6h/shgu_sk/m32 + MTP isolation + reset"
    );
}
