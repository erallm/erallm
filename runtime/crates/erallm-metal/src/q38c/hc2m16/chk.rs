use super::*;

/// `q38c hc2m16chk`: random h / norm / inject / A8 down / up weights; nd + mo at M = Q38_HC2M16_M (16) in one dispatch
/// each vs k_hc2_{nd,mo}_a8_mma8 in 8-token chunks; outputs prefilled with NaN; pass = bitwise equal
pub fn chk() {
    use metal::*;
    let cfg = crate::model_cfg::global_cfg();
    let mt: usize = std::env::var("Q38_HC2M16_M")
        .map(|v| v.parse().unwrap())
        .unwrap_or(16);
    assert!(mt > 8 && mt <= 16);
    let (fd, fh, fl) = (cfg.d, cfg.h(), cfg.hc_lr);
    let (nd_tgs, mo_tgs, part_stride) = (
        cfg.hc_nd_tgs() as u64,
        cfg.hc_mo_tgs() as u64,
        cfg.hc_part_elems() as u64,
    );
    let dev = Device::system_default().unwrap();
    let q = dev.new_command_queue();
    let opts = CompileOptions::new();
    opts.set_fast_math_enabled(false);
    let l16 = dev
        .new_library_with_source(&msl_for(fd, fl, cfg.eps), &opts)
        .unwrap_or_else(|e| panic!("HC2 MMA16 MSL: {e}"));
    let l8 = dev
        .new_library_with_source(&msl_mma8_for(fd, fl, cfg.eps), &opts)
        .unwrap_or_else(|e| panic!("HC2 MMA8 MSL: {e}"));
    let pso = |l: &Library, n: &str| {
        dev.new_compute_pipeline_state_with_function(&l.get_function(n, None).unwrap())
            .unwrap()
    };
    let (nd16, mo16, nd8, mo8, nd1, mo1) = (
        pso(&l16, ND),
        pso(&l16, MO),
        pso(&l8, ND8),
        pso(&l8, MO8),
        pso(&l8, ND1),
        pso(&l8, MO1),
    );
    for (nm, p) in [(ND, &nd16), (MO, &mo16), (ND1, &nd1), (MO1, &mo1)] {
        println!(
            "hc2m16chk {nm}: max threads {} TG mem {} B",
            p.max_total_threads_per_threadgroup(),
            p.static_threadgroup_memory_length()
        );
    }
    let mut z = 0x9E3779B97F4A7C15u64;
    let mut rnd = move || {
        z ^= z << 13;
        z ^= z >> 7;
        z ^= z << 17;
        z
    };
    let sh = MTLResourceOptions::StorageModeShared;
    let tobf = |f: f32| (f.to_bits() >> 16) as u16;
    let mut uni = |a: f32| -> f32 { ((rnd() % 20001) as f32 / 10000.0 - 1.0) * a };
    let hv: Vec<f32> = (0..mt * fh).map(|_| uni(2.0)).collect();
    let wn: Vec<u16> = (0..fh).map(|_| tobf(1.0 + uni(0.5))).collect();
    let wi: Vec<u16> = (0..4 * fh).map(|_| tobf(uni(0.05))).collect();
    let sbu = |rnd: &mut dyn FnMut() -> u64, n: usize| -> Vec<u32> {
        (0..n)
            .map(|_| {
                let sc = 1e-3 * (1.0 + (rnd() % 1000) as f32 / 500.0);
                let b = -(120.0 + (rnd() % 16) as f32) * sc;
                ((sc.to_bits() >> 16) as u32) | ((b.to_bits() >> 16) << 16)
            })
            .collect()
    };
    let mut z2 = 0x2545F4914F6CDD1Du64;
    let mut r2 = move || {
        z2 ^= z2 << 13;
        z2 ^= z2 >> 7;
        z2 ^= z2 << 17;
        z2
    };
    let wd: Vec<u8> = (0..fl * fh).map(|_| r2() as u8).collect();
    let wu: Vec<u8> = (0..fh * fl).map(|_| r2() as u8).collect();
    let sd = sbu(&mut r2, fl * (fh / 64));
    let su = sbu(&mut r2, fh * (fl / 64));
    let bb = |p: *const u8, n: usize| dev.new_buffer_with_data(p as *const _, n as u64, sh);
    let hb = bb(hv.as_ptr() as _, 4 * hv.len());
    let wnb = bb(wn.as_ptr() as _, 2 * wn.len());
    let wib = bb(wi.as_ptr() as _, 2 * wi.len());
    let wdb = bb(wd.as_ptr(), wd.len());
    let wub = bb(wu.as_ptr(), wu.len());
    let sdb = bb(sd.as_ptr() as _, 4 * sd.len());
    let sub = bb(su.as_ptr() as _, 4 * su.len());
    let lens = [mt * fh, mt * 64, mt * 16 * fl, mt * fd, mt * 4];
    let mk = |n: usize| {
        let v = vec![f32::NAN; n];
        bb(v.as_ptr() as _, 4 * n)
    };
    let outs: Vec<Vec<Buffer>> = (0..2)
        .map(|_| lens.iter().map(|&n| mk(n)).collect())
        .collect();
    let cb = q.new_command_buffer();
    let e = cb.new_compute_command_encoder();
    let run = |e: &ComputeCommandEncoderRef,
               nd: &ComputePipelineState,
               mo: &ComputePipelineState,
               o: &[Buffer],
               c: usize,
               mm: u32| {
        let c = c as u64;
        e.set_compute_pipeline_state(nd);
        for (i, (b, off)) in [
            (&hb, 4 * fh as u64 * c),
            (&wnb, 0),
            (&wib, 0),
            (&wdb, 0),
            (&sdb, 0),
            (&o[0], 4 * fh as u64 * c),
            (&o[1], 4 * 64 * c),
            (&o[2], 4 * part_stride * c),
        ]
        .iter()
        .enumerate()
        {
            e.set_buffer(i as u64, Some(b), *off);
        }
        e.set_bytes(8, 4, &mm as *const u32 as *const _);
        e.dispatch_thread_groups(MTLSize::new(nd_tgs, 1, 1), MTLSize::new(256, 1, 1));
        e.set_compute_pipeline_state(mo);
        for (i, (b, off)) in [
            (&o[2], 4 * part_stride * c),
            (&wub, 0),
            (&sub, 0),
            (&o[0], 4 * fh as u64 * c),
            (&o[1], 4 * 64 * c),
            (&o[3], 4 * fd as u64 * c),
            (&o[4], 16 * c),
        ]
        .iter()
        .enumerate()
        {
            e.set_buffer(i as u64, Some(b), *off);
        }
        e.set_bytes(7, 4, &mm as *const u32 as *const _);
        e.dispatch_thread_groups(MTLSize::new(mo_tgs, 1, 1), MTLSize::new(256, 1, 1));
    };
    run(e, &nd16, &mo16, &outs[0], 0, mt as u32);
    for c0 in (0..mt).step_by(8) {
        run(e, &nd8, &mo8, &outs[1], c0, (mt - c0).min(8) as u32);
    }
    e.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    let mut bad = 0;
    for (k, nm) in ["n", "blkp", "part", "mixed", "inj"].iter().enumerate() {
        let a = unsafe { std::slice::from_raw_parts(outs[0][k].contents() as *const f32, lens[k]) };
        let b = unsafe { std::slice::from_raw_parts(outs[1][k].contents() as *const f32, lens[k]) };
        let nn = (0..lens[k])
            .filter(|&i| !a[i].is_finite() || !b[i].is_finite())
            .count();
        let nd = (0..lens[k])
            .filter(|&i| a[i].is_finite() && b[i].is_finite() && a[i].to_bits() != b[i].to_bits())
            .count();
        let mx = a
            .iter()
            .filter(|v| v.is_finite())
            .fold(0f32, |m, v| m.max(v.abs()));
        println!(
            "hc2m16chk M={mt} {nm:6}: diff {nd} unwritten {nn} (max |v| {mx:.3e}) {}",
            if nd + nn == 0 { "PASS" } else { "FAIL" }
        );
        bad += nd + nn;
    }
    println!(
        "hc2m16chk: {}",
        if bad == 0 {
            "ALL PASS (bitwise)"
        } else {
            "FAIL"
        }
    );
    // Also verify M = 1 scalar GEMV (k_hc2_{nd,mo}_a8_m1) vs k_hc2_{nd,mo}_a8_mma8 at M = 1
    let lens1 = [fh, 64, 16 * fl, fd, 4];
    let o1: Vec<Vec<Buffer>> = (0..2)
        .map(|_| lens1.iter().map(|&n| mk(n)).collect())
        .collect();
    let cb1 = q.new_command_buffer();
    let e1 = cb1.new_compute_command_encoder();
    {
        e1.set_compute_pipeline_state(&nd1);
        for (i, b) in [&hb, &wnb, &wib, &wdb, &sdb, &o1[0][0], &o1[0][1], &o1[0][2]]
            .iter()
            .enumerate()
        {
            e1.set_buffer(i as u64, Some(b), 0);
        }
        e1.dispatch_thread_groups(MTLSize::new(nd_tgs, 1, 1), MTLSize::new(256, 1, 1));
        e1.set_compute_pipeline_state(&mo1);
        for (i, b) in [
            &o1[0][2], &wub, &sub, &o1[0][0], &o1[0][1], &o1[0][3], &o1[0][4],
        ]
        .iter()
        .enumerate()
        {
            e1.set_buffer(i as u64, Some(b), 0);
        }
        e1.dispatch_thread_groups(MTLSize::new(mo_tgs, 1, 1), MTLSize::new(256, 1, 1));
    }
    run(e1, &nd8, &mo8, &o1[1], 0, 1);
    e1.end_encoding();
    cb1.commit();
    cb1.wait_until_completed();
    let mut bad1 = 0;
    for (k, nm) in ["n", "blkp", "part", "mixed", "inj"].iter().enumerate() {
        let a = unsafe { std::slice::from_raw_parts(o1[0][k].contents() as *const f32, lens1[k]) };
        let b = unsafe { std::slice::from_raw_parts(o1[1][k].contents() as *const f32, lens1[k]) };
        let nn = (0..lens1[k])
            .filter(|&i| !a[i].is_finite() || !b[i].is_finite())
            .count();
        let (mut mxd, mut n2, mut d2) = (0.0f64, 0.0f64, 0.0f64);
        for i in 0..lens1[k] {
            let diff = (a[i] as f64 - b[i] as f64).abs();
            mxd = mxd.max(diff);
            d2 += diff * diff;
            n2 += (b[i] as f64) * (b[i] as f64);
        }
        let rel = (d2.sqrt()) / n2.sqrt().max(1e-30);
        let ok = nn == 0 && rel < 1e-5;
        println!(
            "hc2m1chk  M=1  {nm:6}: rel={rel:.3e} max_abs={mxd:.3e} unwritten={nn} {}",
            if ok { "PASS" } else { "FAIL" }
        );
        if !ok {
            bad1 += 1;
        }
    }
    assert_eq!(bad1, 0, "hc2m1chk failed");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hc2m16_dual_arch_msl_codegen_125b_and_35b() {
        let m8_35 = msl_mma8_for(2048, 256, 1e-6);
        assert!(m8_35.contains("FD    = 2048u"));
        assert!(m8_35.contains("FH    = 8192u"));
        assert!(m8_35.contains("FLOW  = 256u"));
        assert!(m8_35.contains("SLICE = 512u"));
        assert!(m8_35.contains("NG_SL = 8u"));
        assert!(m8_35.contains("RT_N  = 4u"));
        assert!(m8_35.contains("NWIN  = 2u"));
        assert!(m8_35.contains("kernel void k_hc2_nd_a8_mma8("));
        assert!(m8_35.contains("kernel void k_hc2_mo_a8_mma8("));
        assert!(m8_35.contains("kernel void k_hc2_nd_a8_m1("));
        assert!(m8_35.contains("kernel void k_hc2_mo_a8_m1("));

        let m16_35 = msl_for(2048, 256, 1e-6);
        assert!(m16_35.contains("FD    = 2048u"));
        assert!(m16_35.contains("FH    = 8192u"));
        assert!(m16_35.contains("FLOW  = 256u"));
        assert!(m16_35.contains("kernel void k_hc2_nd_a8_mma16("));
        assert!(m16_35.contains("kernel void k_hc2_mo_a8_mma16("));

        let m8_125 = msl_mma8();
        assert!(
            m8_125.contains("FD    = 2560u")
                && m8_125.contains("FLOW  = 320u")
                && m8_125.contains("RT_N  = 5u")
        );
        assert!(
            m8_125.contains("kernel void k_hc2_nd_a8_m1(")
                && m8_125.contains("kernel void k_hc2_mo_a8_m1(")
        );
        let hc2_35 = crate::hc2::msl_for(2048, 256, 1e-6);
        assert!(hc2_35.contains("FD = 2048u, FNST = 4u, FH = 8192u, FLOW = 256u, NCH = 8u;"));
    }

    #[test]
    fn hc2_m1_mma8_lane_xor_reduction_exact() {
        // Verify CPU emulation of k_hc2_{nd,mo}_a8_m1 lane mapping (fm, fn) + xor-1/xor-8 reduction
        // against direct row-major 8x64 uint8 quantized dot + group sum.
        let mut st = 0x517cc1b727220a95u64;
        let mut next = || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            st
        };
        let mut w_rm = [[0u8; 64]; 8];
        for r in 0..8 {
            for k in 0..64 {
                w_rm[r][k] = (next() & 255) as u8;
            }
        }
        let x: Vec<f32> = (0..64)
            .map(|_| ((next() % 2001) as f32 / 1000.0) - 1.0)
            .collect();
        // Pack 8x64 into 2 x 32-lane MMA8 chunks (same layout as mma8::repack / hc2m16)
        let mut wp = [[[0u8; 8]; 32]; 2];
        for cc in 0..2 {
            for lane in 0..32 {
                let qid = lane >> 2;
                let fm = (qid & 4) + ((lane >> 1) & 3);
                let fn_ = ((qid & 2) << 1) + ((lane & 1) << 1);
                for b in 0..4 {
                    wp[cc][lane][2 * b] = w_rm[fm][cc * 32 + b * 8 + fn_];
                    wp[cc][lane][2 * b + 1] = w_rm[fm][cc * 32 + b * 8 + fn_ + 1];
                }
            }
        }
        // Emulate per-lane dot + sx accumulation and xor-1 / xor-8 reduction
        let mut q = [0.0f32; 32];
        let mut sx = [0.0f32; 32];
        for lane in 0..32 {
            let qid = lane >> 2;
            let fn_ = ((qid & 2) << 1) + ((lane & 1) << 1);
            for cc in 0..2 {
                let mut lq = 0.0f32;
                let mut lsx = 0.0f32;
                for b in 0..4 {
                    let k0 = cc * 32 + b * 8 + fn_;
                    lq = (wp[cc][lane][2 * b] as f32).mul_add(x[k0], lq);
                    lq = (wp[cc][lane][2 * b + 1] as f32).mul_add(x[k0 + 1], lq);
                    lsx += x[k0] + x[k0 + 1];
                }
                q[lane] += lq;
                sx[lane] += lsx;
            }
        }
        let q1: Vec<f32> = (0..32).map(|l| q[l] + q[l ^ 1]).collect();
        let q2: Vec<f32> = (0..32).map(|l| q1[l] + q1[l ^ 8]).collect();
        let s1: Vec<f32> = (0..32).map(|l| sx[l] + sx[l ^ 1]).collect();
        let s2: Vec<f32> = (0..32).map(|l| s1[l] + s1[l ^ 8]).collect();
        let sx_ref: f64 = x.iter().map(|&v| v as f64).sum();
        let mut seen = [false; 8];
        for lane in 0..32 {
            if (lane & 9) == 0 {
                let qid = lane >> 2;
                let fm = (qid & 4) + ((lane >> 1) & 3);
                seen[fm] = true;
                let q_ref: f64 = (0..64).map(|k| (w_rm[fm][k] as f64) * (x[k] as f64)).sum();
                assert!(
                    (q2[lane] as f64 - q_ref).abs() < 1e-3,
                    "row {fm}: got {} ref {q_ref}",
                    q2[lane]
                );
                assert!(
                    (s2[lane] as f64 - sx_ref).abs() < 1e-4,
                    "sx row {fm}: got {} ref {sx_ref}",
                    s2[lane]
                );
            }
        }
        assert!(
            seen.iter().all(|&b| b),
            "all 8 rows must be covered by (lane & 9) == 0"
        );
    }
}
