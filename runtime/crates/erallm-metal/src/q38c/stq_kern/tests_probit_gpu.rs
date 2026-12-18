//! Live Metal GPU tests for opt-in calibrated probit soft-boundary routing (`Qwen4-35B-A3B`, top-8 + 1 probit slot):
//! - `sigma_l == 0` (and `delta >= tau * sigma_l`) reproduces the hard top-8 `(eid, ew)` bit-for-bit through BOTH the
//!   prefill (`k_rtr_topk_pf`) and the decode-wave (`k_rtr_topk_w6h`) writers, with the 9th slot parked on the sentinel.
//! - In-band rows match an independent f64 reference of `q = Phi(delta / (sqrt(2) * sigma_l))` blending and sum to 1.
//! - The sentinel slot is skipped by the combine (`k_moe_write_w6h`) and the planner (`k_stq_moe_plan`): identical bits
//!   to the unskipped zero-weight path, and immune to a NaN-poisoned partial of the dead slot.
//! - Decode `k_rtr_bf16_topk_m1` and prefill `k_rtr_topk_pf` emit identical `(eid, ew)` for identical logits.
use super::*;
use crate::probit::{ProbitRequest, SENTINEL_EID};
use metal::*;

const SIGMA: f32 = 1.0;
const TAU: f32 = 1.5;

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

fn libs(dev: &Device, cfg: &ModelCfg) -> Libs {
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

fn hard_cfg() -> ModelCfg {
    ModelCfg::qwen4_35b()
}

fn probit_cfg() -> ModelCfg {
    let req = ProbitRequest::parse(
        &[
            ("probit_sigma".to_string(), SIGMA.to_string()),
            ("probit_tau".to_string(), TAU.to_string()),
        ]
        .into_iter()
        .collect(),
        |_| None,
    )
    .unwrap()
    .unwrap();
    hard_cfg().with_probit(&req).unwrap()
}

/// Router-logit rows. Row `i` has 8 well separated leaders and a 9th expert `gap[i]` below the 8th.
fn logit_rows(cfg: &ModelCfg, stride: usize, gaps: &[f32], rng: &mut Rng) -> Vec<f32> {
    let mut rows = vec![0.0f32; gaps.len() * stride];
    for (r, &gap) in gaps.iter().enumerate() {
        let row = &mut rows[r * stride..r * stride + cfg.ne];
        for v in row.iter_mut() {
            *v = rng.unit() * 2.0 - 1.0;
        }
        let mut ids: Vec<usize> = (0..cfg.ne).collect();
        for i in 0..9 {
            let j = i + (rng.next_u32() as usize) % (cfg.ne - i);
            ids.swap(i, j);
        }
        for (i, &e) in ids.iter().take(8).enumerate() {
            row[e] = 6.0 - 0.3 * i as f32;
        }
        row[ids[8]] = 6.0 - 0.3 * 7.0 - gap;
    }
    rows
}

/// Independent f64 reference of the routed `(eid, ew)` (value-descending, lowest index on ties).
fn reference(g: &[f32], sigma: f32, tau: f32, k: usize) -> (Vec<u32>, Vec<f64>) {
    let mx = g.iter().cloned().fold(f32::MIN, f32::max) as f64;
    let z: f64 = g.iter().map(|&v| (v as f64 - mx).exp()).sum();
    let p: Vec<f64> = g.iter().map(|&v| (v as f64 - mx).exp() / z).collect();
    let mut idx: Vec<usize> = (0..g.len()).collect();
    idx.sort_by(|&a, &b| p[b].partial_cmp(&p[a]).unwrap().then(a.cmp(&b)));
    let sel = &idx[..k + 1];
    let smk: f64 = sel[..k].iter().map(|&e| p[e]).sum();
    let delta = (g[sel[k - 1]] - g[sel[k]]).max(0.0) as f64;
    let (sigma, tau) = (sigma as f64, tau as f64);
    let mut ew = vec![0.0f64; k + 1];
    let mut eid: Vec<u32> = sel.iter().map(|&e| e as u32).collect();
    if sigma > 0.0 && delta < tau * sigma {
        // q = Phi(delta / (sqrt(2) * sigma)) = 0.5 * (1 + erf(delta / (2 * sigma))).
        let x = delta / (2.0 * sigma);
        let t = 1.0 / (1.0 + 0.3275911 * x);
        let poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t;
        let q = 0.5 * (1.0 + (1.0 - poly * (-x * x).exp()));
        let sm1 = smk - p[sel[k - 1]] + p[sel[k]];
        let c_sh = q / smk + (1.0 - q) / sm1;
        for i in 0..k - 1 {
            ew[i] = p[sel[i]] * c_sh;
        }
        ew[k - 1] = q * p[sel[k - 1]] / smk;
        ew[k] = (1.0 - q) * p[sel[k]] / sm1;
    } else {
        for i in 0..k {
            ew[i] = p[sel[i]] / smk;
        }
        eid[k] = SENTINEL_EID;
    }
    (eid, ew)
}

struct Routed {
    eid: Vec<u32>,
    ew: Vec<f32>,
}

fn route_pf(
    dev: &Device,
    q: &CommandQueue,
    lib: &Libs,
    topk: usize,
    rs: &[f32],
    stride: usize,
    mt: usize,
    sigma_bits: u32,
) -> Routed {
    let b_rs = mk_buf(dev, rs);
    let b_eid = zero_buf(dev, mt * topk * 4);
    let b_ew = zero_buf(dev, mt * topk * 4);
    let b_stats = zero_buf(dev, 32);
    let ps = pso(dev, &lib.main, "k_rtr_topk_pf");
    run(q, |e| {
        e.set_compute_pipeline_state(&ps);
        for (i, b) in [&b_rs, &b_eid, &b_ew].iter().enumerate() {
            e.set_buffer(i as u64, Some(b), 0);
        }
        let cfg = [stride as u32, mt as u32, 0u32, sigma_bits];
        e.set_bytes(3, 16, cfg.as_ptr() as *const _);
        if topk > 8 {
            e.set_buffer(4, Some(&b_stats), 0);
        }
        e.dispatch_thread_groups(MTLSize::new(mt as u64, 1, 1), MTLSize::new(256, 1, 1));
    });
    Routed {
        eid: read(&b_eid, mt * topk),
        ew: read(&b_ew, mt * topk),
    }
}

fn route_w6h(
    dev: &Device,
    q: &CommandQueue,
    lib: &Libs,
    topk: usize,
    rs: &[f32],
    stride: usize,
    mt: usize,
    sigma_bits: u32,
) -> Routed {
    let b_rs = mk_buf(dev, rs);
    let b_eid = zero_buf(dev, mt * topk * 4);
    let b_ew = zero_buf(dev, mt * topk * 4);
    let b_ctl = mk_buf(dev, &[0u32; 8]);
    let b_stats = zero_buf(dev, 32);
    let ps = pso(dev, &lib.w6h, "k_rtr_topk_w6h");
    run(q, |e| {
        e.set_compute_pipeline_state(&ps);
        for (i, b) in [&b_rs, &b_eid, &b_ew, &b_ctl].iter().enumerate() {
            e.set_buffer(i as u64, Some(b), 0);
        }
        let cfg = [stride as u32, 0u32, mt as u32, sigma_bits];
        e.set_bytes(4, 16, cfg.as_ptr() as *const _);
        if topk > 8 {
            e.set_buffer(5, Some(&b_stats), 0);
        }
        e.dispatch_thread_groups(MTLSize::new(mt as u64, 1, 1), MTLSize::new(256, 1, 1));
    });
    Routed {
        eid: read(&b_eid, mt * topk),
        ew: read(&b_ew, mt * topk),
    }
}

fn assert_bits_eq(a: &[f32], b: &[f32], label: &str) {
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert_eq!(x.to_bits(), y.to_bits(), "{label}: ew[{i}] {x} vs {y}");
    }
}

const STRIDE: usize = 256 + 64;
/// Gaps (8th - 9th logit): 0 (tie), inside the band for sigma = 1 (tau * sigma = 1.5), and outside it.
const GAPS: [f32; 8] = [0.0, 0.05, 0.4, 1.0, 1.49, 1.51, 3.0, 8.0];

#[test]
#[ignore = "Metal GPU parity test; run under qrun.sh gpu --"]
fn probit_sigma0_and_out_of_band_match_hard_topk_bit_exact_pf_and_w6h() {
    let dev = Device::system_default().expect("Metal device");
    let q = dev.new_command_queue();
    let (hc, pc) = (hard_cfg(), probit_cfg());
    assert_eq!((hc.topk, pc.topk, pc.base_topk()), (8, 9, 8));
    let (hl, pl) = (libs(&dev, &hc), libs(&dev, &pc));
    let mut rng = Rng(0x5EED_0007);
    let rows = logit_rows(&hc, STRIDE, &GAPS, &mut rng);
    let mt = GAPS.len();
    let sigma_bits = SIGMA.to_bits();

    for (name, route) in [
        (
            "k_rtr_topk_pf",
            route_pf
                as fn(&Device, &CommandQueue, &Libs, usize, &[f32], usize, usize, u32) -> Routed,
        ),
        ("k_rtr_topk_w6h", route_w6h),
    ] {
        let hard = route(&dev, &q, &hl, 8, &rows, STRIDE, mt, 0);
        // (a) sigma_l == 0: exact hard top-8 + sentinel parked in slot 8 for every row
        let zero = route(&dev, &q, &pl, 9, &rows, STRIDE, mt, 0);
        // out-of-band rows with sigma_l > 0 behave exactly like sigma_l == 0
        let live = route(&dev, &q, &pl, 9, &rows, STRIDE, mt, sigma_bits);
        for r in 0..mt {
            let (h, z, l) = (r * 8, r * 9, r * 9);
            assert_eq!(
                &zero.eid[z..z + 8],
                &hard.eid[h..h + 8],
                "{name} row {r} eid"
            );
            assert_bits_eq(
                &zero.ew[z..z + 8],
                &hard.ew[h..h + 8],
                &format!("{name} row {r} sigma=0"),
            );
            assert_eq!(zero.eid[z + 8], SENTINEL_EID, "{name} row {r} sentinel");
            assert_eq!(zero.ew[z + 8].to_bits(), 0, "{name} row {r} dead weight");
            let delta = GAPS[r];
            if delta >= TAU * SIGMA {
                assert_eq!(
                    &live.eid[l..l + 8],
                    &hard.eid[h..h + 8],
                    "{name} row {r} out-of-band eid"
                );
                assert_bits_eq(
                    &live.ew[l..l + 8],
                    &hard.ew[h..h + 8],
                    &format!("{name} row {r} out-of-band"),
                );
                assert_eq!(
                    live.eid[l + 8],
                    SENTINEL_EID,
                    "{name} row {r} out-of-band sentinel"
                );
                assert_eq!(live.ew[l + 8].to_bits(), 0);
            }
        }
        eprintln!("probit {name}: sigma=0 / out-of-band == hard top-8 bit-exact, rows={mt}");
    }
}

#[test]
#[ignore = "Metal GPU parity test; run under qrun.sh gpu --"]
fn probit_in_band_matches_f64_reference_and_pf_equals_w6h() {
    let dev = Device::system_default().expect("Metal device");
    let q = dev.new_command_queue();
    let pc = probit_cfg();
    let pl = libs(&dev, &pc);
    let mut rng = Rng(0xB00B_1E55);
    let rows = logit_rows(&pc, STRIDE, &GAPS, &mut rng);
    let mt = GAPS.len();
    let pf = route_pf(&dev, &q, &pl, 9, &rows, STRIDE, mt, SIGMA.to_bits());
    let w6 = route_w6h(&dev, &q, &pl, 9, &rows, STRIDE, mt, SIGMA.to_bits());
    assert_eq!(pf.eid, w6.eid, "pf vs w6h eid");
    assert_bits_eq(&pf.ew, &w6.ew, "pf vs w6h ew");
    let (mut in_band, mut dead) = (0, 0);
    for r in 0..mt {
        let (e, w) = reference(&rows[r * STRIDE..r * STRIDE + pc.ne], SIGMA, TAU, 8);
        assert_eq!(
            &pf.eid[r * 9..r * 9 + 9],
            &e[..],
            "row {r} eid vs reference"
        );
        let got = &pf.ew[r * 9..r * 9 + 9];
        let sum: f32 = got.iter().sum();
        assert!((sum - 1.0).abs() < 2e-6, "row {r} weights sum {sum}");
        for k in 0..9 {
            assert!(
                (got[k] as f64 - w[k]).abs() < 2e-5,
                "row {r} slot {k}: gpu {} vs ref {}",
                got[k],
                w[k]
            );
        }
        if e[8] == SENTINEL_EID {
            dead += 1;
            assert_eq!(got[8], 0.0);
        } else {
            in_band += 1;
            assert!(
                got[8] > 0.0 && got[7] > 0.0,
                "row {r}: in-band slots must be live"
            );
        }
    }
    assert!(
        in_band >= 3 && dead >= 2,
        "need both regimes: in_band={in_band} dead={dead}"
    );
    eprintln!(
        "probit in-band: {in_band} rows blended, {dead} rows sentinel; matches f64 reference"
    );
}

#[test]
#[ignore = "Metal GPU parity test; run under qrun.sh gpu --"]
fn probit_sentinel_slot_equals_unskipped_zero_weight_path_and_is_skipped_by_plan() {
    let dev = Device::system_default().expect("Metal device");
    let q = dev.new_command_queue();
    let pc = probit_cfg();
    let pl = libs(&dev, &pc);
    let (d, topk, ne) = (pc.d, pc.topk, pc.ne);
    let mut rng = Rng(0xDEAD_5E17);
    let rows = logit_rows(&pc, STRIDE, &GAPS, &mut rng);
    let mt = GAPS.len();
    let routed = route_pf(&dev, &q, &pl, topk, &rows, STRIDE, mt, SIGMA.to_bits());
    let dead_rows: Vec<usize> = (0..mt)
        .filter(|&r| routed.eid[r * topk + 8] == SENTINEL_EID)
        .collect();
    assert!(!dead_rows.is_empty() && dead_rows.len() < mt);

    // Unskipped twin: dead slot gets a valid (distinct) expert id and keeps weight 0.
    let mut eid_valid = routed.eid.clone();
    for &r in &dead_rows {
        let used: Vec<u32> = routed.eid[r * topk..r * topk + 8].to_vec();
        eid_valid[r * topk + 8] = (0..ne as u32).find(|e| !used.contains(e)).unwrap();
    }

    // k_moe_write_w6h: sentinel vs valid-id zero-weight vs sentinel with a NaN-poisoned dead-slot partial.
    let part: Vec<f32> = (0..mt * (topk + 1) * d).map(|_| rng.unit() - 0.5).collect();
    let mut part_poison = part.clone();
    for &r in &dead_rows {
        let base = r * (topk + 1) * d + 8 * d;
        part_poison[base..base + d].fill(f32::NAN);
    }
    let sgw: Vec<u16> = (0..d)
        .map(|_| ((rng.next_u32() & 0x00FF) | 0x3D00) as u16)
        .collect();
    let x: Vec<f32> = (0..mt * d).map(|_| rng.unit() - 0.5).collect();
    let inj = vec![0.75f32; mt * 4];
    let h_len = mt * 4 * d;
    let h_init: Vec<f32> = (0..h_len).map(|_| rng.unit() - 0.5).collect();
    let ps = pso(&dev, &pl.w6h, "k_moe_write_w6h");
    let combine = |part: &[f32], eid: &[u32]| -> Vec<f32> {
        let (b_part, b_ew, b_sgw, b_x, b_inj, b_h) = (
            mk_buf(&dev, part),
            mk_buf(&dev, &routed.ew),
            mk_buf(&dev, &sgw),
            mk_buf(&dev, &x),
            mk_buf(&dev, &inj),
            mk_buf(&dev, &h_init),
        );
        let (b_ctl, b_eid) = (mk_buf(&dev, &[0u32; 8]), mk_buf(&dev, eid));
        run(&q, |e| {
            e.set_compute_pipeline_state(&ps);
            for (i, b) in [
                &b_part, &b_ew, &b_sgw, &b_x, &b_inj, &b_h, &b_part, &b_sgw, &b_ctl, &b_eid,
            ]
            .iter()
            .enumerate()
            {
                e.set_buffer(i as u64, Some(b), 0);
            }
            let cfg = [0u32, 0u32, mt as u32, ne as u32];
            e.set_bytes(10, 16, cfg.as_ptr() as *const _);
            e.dispatch_thread_groups(
                MTLSize::new(pc.d_h128() as u64, mt as u64, 1),
                MTLSize::new(256, 1, 1),
            );
        });
        read(&b_h, h_len)
    };
    let h_sentinel = combine(&part, &routed.eid);
    let h_unskipped = combine(&part, &eid_valid);
    let h_poisoned = combine(&part_poison, &routed.eid);
    assert!(h_sentinel.iter().all(|v| v.is_finite()));
    assert_bits_eq(
        &h_sentinel,
        &h_unskipped,
        "sentinel vs unskipped zero-weight combine",
    );
    assert_bits_eq(
        &h_sentinel,
        &h_poisoned,
        "sentinel combine ignores poisoned dead slot",
    );

    // k_stq_moe_plan (M = 1, dead row): the sentinel slot yields exactly one task fewer than the unskipped twin.
    let r = dead_rows[0];
    let plan_tasks = |eid: &[u32]| -> u32 {
        let b_eid = mk_buf(&dev, &eid[r * topk..r * topk + topk]);
        let b_ctl = mk_buf(&dev, &[0u32; 8]);
        let b_tasks = zero_buf(&dev, 64 * 16);
        let (b_egu, b_edn, b_nt) = (zero_buf(&dev, 32), zero_buf(&dev, 16), zero_buf(&dev, 16));
        let ps = pso(&dev, &pl.main, "k_stq_moe_plan");
        run(&q, |e| {
            e.set_compute_pipeline_state(&ps);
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
        read::<u32>(&b_nt, 1)[0]
    };
    let (skipped, unskipped) = (plan_tasks(&routed.eid), plan_tasks(&eid_valid));
    assert_eq!(
        skipped + 1,
        unskipped,
        "planner must drop the sentinel slot"
    );
    eprintln!(
        "probit sentinel: combine bit-identical to zero-weight path ({} dead rows), planner tasks {skipped} vs {unskipped}",
        dead_rows.len()
    );
}

#[test]
#[ignore = "Metal GPU parity test; run under qrun.sh gpu --"]
fn probit_decode_router_m1_and_prefill_router_pf_emit_identical_eid_ew() {
    let dev = Device::system_default().expect("Metal device");
    let q = dev.new_command_queue();
    let pc = probit_cfg();
    let pl = libs(&dev, &pc);
    let (d, ne, topk) = (pc.d, pc.ne, pc.topk);
    let mut rng = Rng(0xC0FF_EE11);
    let w: Vec<u16> = (0..ne * d)
        .map(|_| ((rng.next_u32() & 0x00FF) | 0x3D00) as u16)
        .collect();
    let b_w = mk_buf(&dev, &w);
    let ps_m1 = pso(&dev, &pl.main, "k_rtr_bf16_topk_m1");
    let (mut live_rows, mut dead_rows) = (0, 0);
    for sigma in [0.0f32, 0.05, SIGMA] {
        for _ in 0..6 {
            let x: Vec<f32> = (0..d).map(|_| rng.unit() - 0.5).collect();
            let (b_x, b_rs) = (mk_buf(&dev, &x), zero_buf(&dev, STRIDE * 4));
            let (b_eid, b_ew) = (zero_buf(&dev, topk * 4), zero_buf(&dev, topk * 4));
            let (b_ctr, b_ctl) = (mk_buf(&dev, &[0u32; 4]), mk_buf(&dev, &[0u32; 8]));
            let b_stats = zero_buf(&dev, 32);
            run(&q, |e| {
                e.set_compute_pipeline_state(&ps_m1);
                for (i, b) in [&b_w, &b_x, &b_rs, &b_eid, &b_ew, &b_ctr, &b_ctl]
                    .iter()
                    .enumerate()
                {
                    e.set_buffer(i as u64, Some(b), 0);
                }
                let cfg = [STRIDE as u32, 0u32, 0u32, sigma.to_bits()];
                e.set_bytes(7, 16, cfg.as_ptr() as *const _);
                e.set_buffer(8, Some(&b_stats), 0);
                e.dispatch_thread_groups(
                    MTLSize::new(pc.rtr_tgs() as u64, 1, 1),
                    MTLSize::new(256, 1, 1),
                );
            });
            let rs: Vec<f32> = read(&b_rs, STRIDE);
            let dec = Routed {
                eid: read(&b_eid, topk),
                ew: read(&b_ew, topk),
            };
            let pf = route_pf(&dev, &q, &pl, topk, &rs, STRIDE, 1, sigma.to_bits());
            assert_eq!(dec.eid, pf.eid, "sigma={sigma}: decode vs prefill eid");
            assert_bits_eq(
                &dec.ew,
                &pf.ew,
                &format!("sigma={sigma}: decode vs prefill ew"),
            );
            let (e, wref) = reference(&rs[..ne], sigma, TAU, 8);
            assert_eq!(dec.eid, e, "sigma={sigma}: eid vs reference");
            for k in 0..topk {
                assert!(
                    (dec.ew[k] as f64 - wref[k]).abs() < 2e-5,
                    "sigma={sigma} slot {k}"
                );
            }
            if dec.eid[8] == SENTINEL_EID {
                dead_rows += 1;
            } else {
                live_rows += 1;
            }
        }
    }
    assert!(
        live_rows > 0 && dead_rows > 0,
        "live={live_rows} dead={dead_rows}"
    );
    eprintln!("probit decode m1 == prefill pf: live={live_rows} dead={dead_rows}");
}

#[test]
#[ignore = "Metal GPU parity test; run under qrun.sh gpu --"]
fn probit_in_band_rounded_zero_ninth_weight_emits_sentinel() {
    let dev = Device::system_default().expect("Metal device");
    let q = dev.new_command_queue();
    let req = crate::probit::ProbitRequest {
        sigma: crate::probit::ProbitSigma::Ramp(1.0),
        tau: 10.0,
        mode: crate::probit::ProbitMode::Ref,
        taper_lo: None,
    };
    let pc = ModelCfg::qwen4_35b().with_probit(&req).unwrap();
    let pl = libs(&dev, &pc);
    // Construct rows directly with low background (-20.0) so large gaps stay genuine rank-9 experts:
    // - rows 0, 1: in-band (delta=9.0, 9.5 < tau*sigma=10.0), erf(delta/(2*sigma)) rounds q to 1.0f -> w9 == 0.0f -> SENTINEL_EID.
    // - row 2: in-band (delta=0.5), w9 > 0.0f -> live 9th expert (proves probit branch is active).
    let gaps = [9.0f32, 9.5f32, 0.5f32];
    let mut rows = vec![-20.0f32; gaps.len() * STRIDE];
    for (r, &gap) in gaps.iter().enumerate() {
        let row = &mut rows[r * STRIDE..r * STRIDE + pc.ne];
        for i in 0..8 {
            row[i] = 6.0 - 0.3 * i as f32;
        }
        row[8] = 6.0 - 0.3 * 7.0 - gap;
    }
    let pf = route_pf(
        &dev,
        &q,
        &pl,
        pc.topk,
        &rows,
        STRIDE,
        gaps.len(),
        1.0f32.to_bits(),
    );
    let w6h = route_w6h(
        &dev,
        &q,
        &pl,
        pc.topk,
        &rows,
        STRIDE,
        gaps.len(),
        1.0f32.to_bits(),
    );
    for (tag, r) in [("pf", &pf), ("w6h", &w6h)] {
        for row in 0..2 {
            assert_eq!(
                r.ew[row * pc.topk + 8],
                0.0,
                "{tag} row {row}: expected saturated w9 == 0.0"
            );
            assert_eq!(
                r.eid[row * pc.topk + 8],
                SENTINEL_EID,
                "{tag} row {row}: saturated zero w9 must emit sentinel eid"
            );
        }
        assert!(
            r.ew[2 * pc.topk + 8] > 0.0,
            "{tag} control row 2: expected live w9 > 0.0"
        );
        assert_eq!(
            r.eid[2 * pc.topk + 8],
            8,
            "{tag} control row 2: expected live expert 8"
        );
    }
    // Pin calibration convention directly at delta == sigma: Phi(1 / sqrt(2)) == 0.7602499389... (not Phi(1) == 0.84134).
    let mut eq_row = vec![-20.0f32; STRIDE];
    for i in 0..8 {
        eq_row[i] = 6.0;
    }
    eq_row[8] = 5.0; // delta = 1.0 == sigma = 1.0
    let eq_pf = route_pf(&dev, &q, &pl, pc.topk, &eq_row, STRIDE, 1, 1.0f32.to_bits());
    // With equal top-8 logits (p0..p7 = p, p8 = p/e), smk = 8p, sm1 = (7 + 1/e)p,
    // w7 = q / 8 and w8 = (1 - q) * (1/e) / (7 + 1/e).
    let q_exact = 0.760_249_938_906_523_3_f64;
    let inv_e = (-1.0_f64).exp();
    let w7_exp = q_exact / 8.0;
    let w8_exp = (1.0 - q_exact) * inv_e / (7.0 + inv_e);
    assert!(
        (eq_pf.ew[7] as f64 - w7_exp).abs() < 2e-6,
        "delta==sigma w7={} expected {} (Phi(1/sqrt(2)))",
        eq_pf.ew[7],
        w7_exp
    );
    assert!(
        (eq_pf.ew[8] as f64 - w8_exp).abs() < 2e-6,
        "delta==sigma w8={} expected {} (Phi(1/sqrt(2)))",
        eq_pf.ew[8],
        w8_exp
    );
    eprintln!("probit saturation: in-band rounded-zero w9 emits SENTINEL_EID on pf and w6h; Phi(1/sqrt(2)) pinned");
}
