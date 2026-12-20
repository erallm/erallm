//! Live Metal GPU parity tests for multi-boundary Top-(K+2) probit routing (`probit_mode=k10`,
//! runtime `topk = 10`), optional `C^1` cubic Hermite cutoff taper, exact `0/1/2` dispatch stats,
//! and double-dead-slot sentinel safety across planner (`k_stq_moe_plan`) and combine (`k_moe_write_w6h`).
use super::*;
use crate::probit::{
    probit_write_k10_ref, read_stats_buf, reset_stats_buf, stats_buf_offset, ProbitMode,
    ProbitRequest, ProbitSigma, BASE_TOPK, SENTINEL_EID,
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

fn mk_cfg(sigma: f32, tau: f32, mode: ProbitMode, taper_lo: Option<f32>) -> ModelCfg {
    let req = ProbitRequest {
        sigma: ProbitSigma::Ramp(sigma),
        tau,
        mode,
        taper_lo,
    };
    ModelCfg::qwen4_35b().with_probit(&req).unwrap()
}

fn assert_bits_eq(a: &[f32], b: &[f32], label: &str) {
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert_eq!(x.to_bits(), y.to_bits(), "{label}: ew[{i}] {x} vs {y}");
    }
}

/// Deterministic logit rows with controlled `(d9, d10)` gaps below rank-8 (`z_7 = 3.9`).
fn k10_logit_rows(ne: usize, pairs: &[(f32, f32)], rng: &mut Rng) -> Vec<f32> {
    let mut rows = vec![-20.0f32; pairs.len() * STRIDE];
    for (r, &(d9, d10)) in pairs.iter().enumerate() {
        let row = &mut rows[r * STRIDE..r * STRIDE + ne];
        for v in row.iter_mut() {
            *v = -12.0 + rng.unit() * 2.0;
        }
        let mut ids: Vec<usize> = (0..ne).collect();
        for i in 0..10 {
            let j = i + (rng.next_u32() as usize) % (ne - i);
            ids.swap(i, j);
        }
        for (i, &e) in ids.iter().take(8).enumerate() {
            row[e] = 6.0 - 0.3 * i as f32;
        }
        let z7 = 6.0 - 0.3 * 7.0;
        row[ids[8]] = z7 - d9;
        row[ids[9]] = z7 - d10;
    }
    rows
}

fn ref_k10_from_logits(
    row: &[f32],
    sigma: f32,
    tau: f32,
    taper_lo: Option<f32>,
) -> ([u32; 10], [f32; 10]) {
    let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let ex: Vec<f32> = row.iter().map(|&v| (v - mx).exp()).collect();
    let z: f32 = ex.iter().sum();
    let p: Vec<f32> = ex.iter().map(|&v| v / z).collect();
    let mut idx: Vec<usize> = (0..row.len()).collect();
    idx.sort_by(|&a, &b| p[b].total_cmp(&p[a]).then(a.cmp(&b)));
    let sk: [u32; 10] = std::array::from_fn(|k| idx[k] as u32);
    let pk: [f32; 10] = std::array::from_fn(|k| p[idx[k]]);
    let lg_b = [row[idx[6]], row[idx[7]], row[idx[8]], row[idx[9]]];
    probit_write_k10_ref(&sk, &pk, lg_b, sigma, tau, taper_lo)
}

fn route_pf(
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

fn route_w6h(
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
fn probit_k10_gpu_parity_taper_stats_and_double_sentinel_safety() {
    let dev = Device::system_default().expect("Metal device");
    let q = dev.new_command_queue();
    let hard_cfg = ModelCfg::qwen4_35b();
    let ref_cfg = mk_cfg(1.0, 2.0, ProbitMode::Ref, Some(1.0));
    let k10_untap_cfg = mk_cfg(1.0, 2.0, ProbitMode::K10, None);
    let k10_tap_cfg = mk_cfg(1.0, 2.0, ProbitMode::K10, Some(1.0));
    assert_eq!((k10_tap_cfg.topk, k10_tap_cfg.base_topk()), (10, 8));
    let (hard_l, ref_l, k10_u_l, k10_t_l) = (
        compile_libs(&dev, &hard_cfg),
        compile_libs(&dev, &ref_cfg),
        compile_libs(&dev, &k10_untap_cfg),
        compile_libs(&dev, &k10_tap_cfg),
    );

    // Covers all 3 branches + taper sub-regimes (sigma = 1.0, tau = 2.0, taper_lo = 1.0):
    //   row 0: out-of-band (2.5, 3.0) -> 0 extra
    //   row 1: exact cutoff (2.0, 2.5) -> 0 extra
    //   row 2: single-boundary k9 (0.5, 2.5) -> 1 extra
    //   row 3: single-boundary k9 tapered (1.5, 2.0) -> 1 extra
    //   row 4: double-boundary untapered (0.0, 0.0) -> 2 extra
    //   row 5: double-boundary untapered (0.25, 0.75) -> 2 extra
    //   row 6: double-boundary tapered (0.4, 1.5) -> 2 extra
    //   row 7: double-boundary tapered near cutoff (1.2, 1.95) -> 2 extra
    let pairs = [
        (2.5f32, 3.0f32),
        (2.0, 2.5),
        (0.5, 2.5),
        (1.5, 2.0),
        (0.0, 0.0),
        (0.25, 0.75),
        (0.4, 1.5),
        (1.2, 1.95),
    ];
    let mt = pairs.len();
    let mut rng = Rng(0x410A_2026);
    let rows = k10_logit_rows(hard_cfg.ne, &pairs, &mut rng);
    let b_stats = zero_buf(&dev, 32);

    let (hard_id, hard_w) = route_pf(&dev, &q, &hard_l, 8, &rows, mt, 0, &b_stats, 0);
    let (ref_id, ref_w) = route_pf(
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
    reset_stats_buf(&b_stats);
    let (pf_u_id, pf_u_w) = route_pf(
        &dev,
        &q,
        &k10_u_l,
        10,
        &rows,
        mt,
        1.0f32.to_bits(),
        &b_stats,
        0,
    );
    let st_u = read_stats_buf(&b_stats);
    // Exact extras: 0 + 0 + 1 + 1 + 2 + 2 + 2 + 2 = 10 across 8 rows -> k_eff = 9.25.
    assert_eq!((st_u.extra_dispatches, st_u.total_token_layers), (10, 8));

    reset_stats_buf(&b_stats);
    let (pf_t_id, pf_t_w) = route_pf(
        &dev,
        &q,
        &k10_t_l,
        10,
        &rows,
        mt,
        1.0f32.to_bits(),
        &b_stats,
        stats_buf_offset(0, k10_tap_cfg.nl),
    );
    let (w6_t_id, w6_t_w) = route_w6h(
        &dev,
        &q,
        &k10_t_l,
        10,
        &rows,
        mt,
        1.0f32.to_bits(),
        &b_stats,
        stats_buf_offset(39, k10_tap_cfg.nl),
    );
    // MTP call at offset 16 must NOT perturb trunk counters at offset 0.
    let (mtp_id, mtp_w) = route_pf(
        &dev,
        &q,
        &k10_t_l,
        10,
        &rows,
        mt,
        0,
        &b_stats,
        stats_buf_offset(40, k10_tap_cfg.nl),
    );
    let st_t = read_stats_buf(&b_stats);
    assert_eq!((st_t.extra_dispatches, st_t.total_token_layers), (20, 16));
    assert_eq!(pf_t_id, w6_t_id, "k10 taper pf vs w6h eid");
    assert_bits_eq(&pf_t_w, &w6_t_w, "k10 taper pf vs w6h ew");

    let mut max_err_u = 0.0f32;
    let mut max_err_t = 0.0f32;
    for (r, &(d9, d10)) in pairs.iter().enumerate() {
        let row = &rows[r * STRIDE..r * STRIDE + hard_cfg.ne];
        let (eu_id, eu_w) = ref_k10_from_logits(row, 1.0, 2.0, None);
        let (et_id, et_w) = ref_k10_from_logits(row, 1.0, 2.0, Some(1.0));
        assert_eq!(&pf_u_id[r * 10..r * 10 + 10], &eu_id[..], "untap row {r}");
        assert_eq!(&pf_t_id[r * 10..r * 10 + 10], &et_id[..], "tap row {r}");
        for k in 0..10 {
            max_err_u = max_err_u.max((pf_u_w[r * 10 + k] - eu_w[k]).abs());
            max_err_t = max_err_t.max((pf_t_w[r * 10 + k] - et_w[k]).abs());
        }
        // sigma == 0 (MTP) == hard top-8 bit-for-bit, sentinels in slots 8 & 9.
        assert_eq!(&mtp_id[r * 10..r * 10 + 8], &hard_id[r * 8..r * 8 + 8]);
        assert_bits_eq(
            &mtp_w[r * 10..r * 10 + 8],
            &hard_w[r * 8..r * 8 + 8],
            &format!("mtp row {r}"),
        );
        assert_eq!(
            (mtp_id[r * 10 + 8], mtp_id[r * 10 + 9]),
            (SENTINEL_EID, SENTINEL_EID)
        );
        assert_eq!(
            (mtp_w[r * 10 + 8].to_bits(), mtp_w[r * 10 + 9].to_bits()),
            (0, 0)
        );
        if d9 >= 2.0 {
            assert_bits_eq(
                &pf_t_w[r * 10..r * 10 + 8],
                &hard_w[r * 8..r * 8 + 8],
                &format!("oob row {r}"),
            );
            assert_eq!(
                (pf_t_id[r * 10 + 8], pf_t_id[r * 10 + 9]),
                (SENTINEL_EID, SENTINEL_EID)
            );
        } else if d10 >= 2.0 {
            assert_eq!(&pf_t_id[r * 10..r * 10 + 9], &ref_id[r * 9..r * 9 + 9]);
            assert_bits_eq(
                &pf_t_w[r * 10..r * 10 + 9],
                &ref_w[r * 9..r * 9 + 9],
                &format!("single-boundary row {r}"),
            );
            assert_eq!(
                (pf_t_id[r * 10 + 9], pf_t_w[r * 10 + 9].to_bits()),
                (SENTINEL_EID, 0)
            );
        } else if d10 <= 1.0 {
            assert_bits_eq(
                &pf_t_w[r * 10..r * 10 + 10],
                &pf_u_w[r * 10..r * 10 + 10],
                &format!("below taper_lo row {r}"),
            );
        } else {
            assert!(pf_t_w[r * 10 + 9] > 0.0 && pf_t_w[r * 10 + 9] < pf_u_w[r * 10 + 9]);
        }
    }
    assert!(max_err_u < 1e-6, "k10 untap max_err={max_err_u}");
    assert!(max_err_t < 1e-6, "k10 taper max_err={max_err_t}");

    // Double-sentinel combine & planner safety: NaN-poisoned slots 8 & 9 on dead rows leak zero NaNs.
    let (d, topk, ne) = (k10_tap_cfg.d, k10_tap_cfg.topk, k10_tap_cfg.ne);
    let part: Vec<f32> = (0..mt * (topk + 1) * d).map(|_| rng.unit() - 0.5).collect();
    let mut part_poison = part.clone();
    for r in 0..mt {
        for slot in [8usize, 9usize] {
            if pf_t_id[r * topk + slot] == SENTINEL_EID {
                let base = (r * (topk + 1) + slot) * d;
                part_poison[base..base + d].fill(f32::NAN);
            }
        }
    }
    let sgw: Vec<u16> = (0..d)
        .map(|_| ((rng.next_u32() & 0x00FF) | 0x3D00) as u16)
        .collect();
    let x: Vec<f32> = (0..mt * d).map(|_| rng.unit() - 0.5).collect();
    let inj = vec![0.75f32; mt * 4];
    let h_init: Vec<f32> = (0..mt * 4 * d).map(|_| rng.unit() - 0.5).collect();
    let ps_w = pso(&dev, &k10_t_l.w6h, "k_moe_write_w6h");
    let run_combine = |p_slice: &[f32]| -> Vec<f32> {
        let (b_p, b_ew, b_sgw, b_x, b_inj, b_h, b_ctl, b_eid) = (
            mk_buf(&dev, p_slice),
            mk_buf(&dev, &pf_t_w),
            mk_buf(&dev, &sgw),
            mk_buf(&dev, &x),
            mk_buf(&dev, &inj),
            mk_buf(&dev, &h_init),
            mk_buf(&dev, &[0u32; 8]),
            mk_buf(&dev, &pf_t_id),
        );
        run(&q, |e| {
            e.set_compute_pipeline_state(&ps_w);
            for (i, b) in [
                &b_p, &b_ew, &b_sgw, &b_x, &b_inj, &b_h, &b_p, &b_sgw, &b_ctl, &b_eid,
            ]
            .iter()
            .enumerate()
            {
                e.set_buffer(i as u64, Some(b), 0);
            }
            let cfg = [0u32, 0u32, mt as u32, ne as u32];
            e.set_bytes(10, 16, cfg.as_ptr() as *const _);
            e.dispatch_thread_groups(
                MTLSize::new(k10_tap_cfg.d_h128() as u64, mt as u64, 1),
                MTLSize::new(256, 1, 1),
            );
        });
        read(&b_h, mt * 4 * d)
    };
    let h_clean = run_combine(&part);
    let h_poison = run_combine(&part_poison);
    assert!(h_poison.iter().all(|v| v.is_finite()));
    assert_bits_eq(&h_clean, &h_poison, "k10 double-sentinel combine");

    // Planner check (M=1 on row 0 with 2 dead slots -> 8 tasks; row 2 with 1 dead slot -> 9; row 4 -> 10).
    let ps_plan = pso(&dev, &k10_t_l.main, "k_stq_moe_plan");
    for (row_i, want_tasks) in [(0usize, 8u32), (2, 9), (4, 10)] {
        let b_eid = mk_buf(&dev, &pf_t_id[row_i * topk..row_i * topk + topk]);
        let b_ctl = mk_buf(&dev, &[0u32; 8]);
        let b_tasks = zero_buf(&dev, 64 * 16);
        let (b_egu, b_edn, b_nt) = (zero_buf(&dev, 32), zero_buf(&dev, 16), zero_buf(&dev, 16));
        run(&q, |e| {
            e.set_compute_pipeline_state(&ps_plan);
            for (i, b) in [&b_eid, &b_ctl, &b_tasks, &b_egu, &b_edn, &b_nt]
                .iter()
                .enumerate()
            {
                e.set_buffer(i as u64, Some(b), 0);
            }
            let cfg = [1u32, 0u32, ne as u32, 0u32];
            e.set_bytes(6, 16, cfg.as_ptr() as *const _);
            e.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(ne as u64, 1, 1));
        });
        assert_eq!(read::<u32>(&b_nt, 1)[0], want_tasks, "plan row {row_i}");
    }
    eprintln!(
        "probit k10 GPU parity: max_err_u={max_err_u:.2e}, max_err_t={max_err_t:.2e}, stats=20/16, plan=8/9/10"
    );
}

#[test]
#[ignore = "Metal GPU parity test; run under qrun.sh gpu --"]
fn probit_k10_simd_matches_scalar_on_softmax_tie_reordered_logits() {
    let dev = Device::system_default().expect("Metal device");
    let q = dev.new_command_queue();
    let sigma = 1.0e-8f32;
    let tau = 2.0f32;
    let cfg = mk_cfg(sigma, tau, ProbitMode::K10, None);
    let lib = compile_libs(&dev, &cfg);
    // Construct a nonzero-probability softmax tie (`exp(-2.5e-8) == exp(-1.0e-8) == 1.0f` in FP32,
    // so experts 0..9 tie at `p = 0.1 > 0` and sort by expert ID). Raw logits are non-monotone:
    // `z_7 = 0`, `z_8 = -2.5e-8`, `z_9 = -1.0e-8` -> `d9 = 2.5e-8 >= tau*sigma = 2.0e-8` while
    // `d10 = 1.0e-8 < tau*sigma`. Without the `d9` gate in `stq_probit_write_k10_simd`, `w6h`
    // enters QMC and emits live slots 8 & 9 (`w > 0`, `extra = 2`), whereas scalar `pf` and
    // Rust reference emit Branch 0 hard top-8 (`w[0..8] = 0.125`, 2 sentinels, `extra = 0`).
    let mut row = vec![-200.0f32; STRIDE];
    for v in row.iter_mut().take(8) {
        *v = 0.0;
    }
    row[8] = -2.5e-8;
    row[9] = -1.0e-8;
    let b_stats = zero_buf(&dev, 32);
    reset_stats_buf(&b_stats);
    let (pf_id, pf_w) = route_pf(&dev, &q, &lib, 10, &row, 1, sigma.to_bits(), &b_stats, 0);
    let st_pf = read_stats_buf(&b_stats);
    reset_stats_buf(&b_stats);
    let (w6_id, w6_w) = route_w6h(&dev, &q, &lib, 10, &row, 1, sigma.to_bits(), &b_stats, 0);
    let st_w6 = read_stats_buf(&b_stats);
    let (ref_id, ref_w) = ref_k10_from_logits(&row[..cfg.ne], sigma, tau, None);
    assert_eq!(pf_id, ref_id, "pf vs ref on softmax-tie non-monotone row");
    assert_eq!(
        w6_id, pf_id,
        "w6h SIMD vs pf scalar eid on d10 < tau*sigma <= d9"
    );
    assert_bits_eq(
        &w6_w,
        &pf_w,
        "w6h SIMD vs pf scalar ew on d10 < tau*sigma <= d9",
    );
    assert_bits_eq(
        &w6_w,
        &ref_w,
        "w6h SIMD vs Rust ref ew on d10 < tau*sigma <= d9",
    );
    assert_eq!((w6_id[8], w6_id[9]), (SENTINEL_EID, SENTINEL_EID));
    assert_eq!((w6_w[8].to_bits(), w6_w[9].to_bits()), (0, 0));
    assert_eq!((st_pf.extra_dispatches, st_pf.total_token_layers), (0, 1));
    assert_eq!((st_w6.extra_dispatches, st_w6.total_token_layers), (0, 1));
}
