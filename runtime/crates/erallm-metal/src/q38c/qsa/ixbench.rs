use super::*;

/// `q38c ixbench [cnt list]` (Q38_TMAX >= 4 max cnt): k_ix_score + k_ix_topk / k_ix_topk2 at cnt blocks: both selections vs an
/// exact CPU top-512 (descending order key, ties lowest index) on the GPU scores and on a heavy-tie score vector; time per
/// dispatch (13 per command buffer = one decode step's attention layers incl. MTP)
pub fn ixbench(cnts: &[usize]) {
    use metal::*;
    let dev = Device::system_default().unwrap();
    let q = dev.new_command_queue();
    let opts = CompileOptions::new();
    opts.set_fast_math_enabled(false);
    let lib = dev
        .new_library_with_source(&crate::eng::library_src(), &opts)
        .unwrap_or_else(|e| panic!("MSL: {e}"));
    let ps = |n: &str| {
        dev.new_compute_pipeline_state_with_function(&lib.get_function(n, None).unwrap())
            .unwrap()
    };
    let (psc, pt1, pt2, psm) = (
        ps("k_ix_score"),
        ps("k_ix_topk"),
        ps("k_ix_topk2"),
        ps("k_ix_score_m"),
    );
    let pt3 = (crate::eng::tmax() <= 32768).then(|| ps("k_ix_topk3"));
    let maxc = *cnts.iter().max().unwrap();
    assert!(
        4 * maxc <= crate::eng::tmax(),
        "Q38_TMAX {} < 4 x {maxc}",
        crate::eng::tmax()
    );
    let sh = MTLResourceOptions::StorageModeShared;
    let mut x = 0x9E3779B97F4A7C15u64;
    let mut rnd = move || {
        let mut a = 0f32;
        for _ in 0..4 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            a += (x >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
        }
        a
    };
    let iqv: Vec<f32> = (0..3 * 512).map(|_| rnd()).collect();
    let ikv: Vec<f32> = (0..maxc * 128).map(|_| rnd()).collect();
    let nb = |v: &[f32]| dev.new_buffer_with_data(v.as_ptr() as *const _, (4 * v.len()) as u64, sh);
    let (iq, ik) = (nb(&iqv), nb(&ikv));
    let sc = dev.new_buffer((4 * maxc) as u64, sh);
    let (s1, s2, s3) = (
        dev.new_buffer(4 * 512, sh),
        dev.new_buffer(4 * 512, sh),
        dev.new_buffer(4 * 512, sh),
    );
    let ctl = dev.new_buffer(64, sh);
    let s6 = dev.new_buffer(4 * 6 * 512, sh);
    let zero = 0u32;
    let okey = |f: f32| {
        let u = f.to_bits();
        if u & 0x8000_0000 != 0 {
            !u
        } else {
            u | 0x8000_0000
        }
    };
    let cpu = |v: &[f32]| -> Vec<u32> {
        let mut ix: Vec<u32> = (0..v.len() as u32).collect();
        ix.sort_by(|&a, &b| {
            okey(v[b as usize])
                .cmp(&okey(v[a as usize]))
                .then(a.cmp(&b))
        });
        let mut t = ix[..512].to_vec();
        t.sort();
        t
    };
    let rd = |b: &Buffer, n: usize| unsafe {
        std::slice::from_raw_parts(b.contents() as *const u32, n).to_vec()
    };
    let enc = |e: &ComputeCommandEncoderRef, k: u8, c: usize| match k {
        0 => {
            e.set_compute_pipeline_state(&psc);
            for (i, b) in [&iq, &ik, &sc, &ctl].iter().enumerate() {
                e.set_buffer(i as u64, Some(b), 0);
            }
            e.set_bytes(4, 4, &zero as *const u32 as *const _);
            e.dispatch_thread_groups(
                MTLSize::new(c.div_ceil(8) as u64, 1, 1),
                MTLSize::new(256, 1, 1),
            );
        }
        3 => {
            e.set_compute_pipeline_state(pt3.as_ref().expect("k_ix_topk3 (Q38_TMAX <= 32768)"));
            for (i, b) in [&sc, &s3, &ctl].iter().enumerate() {
                e.set_buffer(i as u64, Some(b), 0);
            }
            e.set_bytes(3, 4, &zero as *const u32 as *const _);
            e.set_bytes(4, 4, &zero as *const u32 as *const _);
            e.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(1024, 1, 1));
        }
        4 => {
            e.set_compute_pipeline_state(pt3.as_ref().unwrap());
            for (i, b) in [&sc, &s6, &ctl].iter().enumerate() {
                e.set_buffer(i as u64, Some(b), 0);
            }
            e.set_bytes(3, 4, &zero as *const u32 as *const _);
            e.set_bytes(4, 4, &zero as *const u32 as *const _);
            e.dispatch_thread_groups(MTLSize::new(6, 1, 1), MTLSize::new(1024, 1, 1));
        }
        _ => {
            e.set_compute_pipeline_state(if k == 1 { &pt1 } else { &pt2 });
            for (i, b) in [&sc, if k == 1 { &s1 } else { &s2 }, &ctl]
                .iter()
                .enumerate()
            {
                e.set_buffer(i as u64, Some(b), 0);
            }
            e.set_bytes(3, 4, &zero as *const u32 as *const _);
            e.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(256, 1, 1));
        }
    };
    let run = |ks: &[u8], c: usize, n: usize| -> f64 {
        let cb = q.new_command_buffer();
        let e = cb.new_compute_command_encoder();
        for _ in 0..n {
            for &k in ks {
                enc(e, k, c);
            }
        }
        e.end_encoding();
        let t = std::time::Instant::now();
        cb.commit();
        cb.wait_until_completed();
        assert!(
            cb.status() != MTLCommandBufferStatus::Error,
            "command buffer error"
        );
        t.elapsed().as_secs_f64()
    };
    // fused M = 3 score (positions 4c - 3 .. 4c - 1: cnt c - 1, c - 1, c) vs three k_ix_score dispatches: rows bit for bit, time
    let scw = crate::eng::tmax() / 4;
    let (sa, sb) = (
        dev.new_buffer((4 * 3 * scw) as u64, sh),
        dev.new_buffer((4 * 3 * scw) as u64, sh),
    );
    let three = 3u32;
    let enc3 = |e: &ComputeCommandEncoderRef, fused: bool, c: usize| {
        if fused {
            e.set_compute_pipeline_state(&psm);
            for (i, b) in [&iq, &ik, &sb, &ctl].iter().enumerate() {
                e.set_buffer(i as u64, Some(b), 0);
            }
            e.set_bytes(4, 4, &three as *const u32 as *const _);
            e.dispatch_thread_groups(
                MTLSize::new(c.div_ceil(8) as u64, 1, 1),
                MTLSize::new(256, 1, 1),
            );
        } else {
            for t in 0..3u32 {
                let ct = (4 * c - 3 + t as usize + 1) / 4;
                e.set_compute_pipeline_state(&psc);
                for (i, (b, o)) in [
                    (&iq, 4 * 512 * t as u64),
                    (&ik, 0),
                    (&sa, 4 * (t as usize * scw) as u64),
                    (&ctl, 0),
                ]
                .iter()
                .enumerate()
                {
                    e.set_buffer(i as u64, Some(b), *o);
                }
                e.set_bytes(4, 4, &t as *const u32 as *const _);
                e.dispatch_thread_groups(
                    MTLSize::new(ct.div_ceil(8) as u64, 1, 1),
                    MTLSize::new(256, 1, 1),
                );
            }
        }
    };
    let run3 = |fused: bool, c: usize, n: usize| -> f64 {
        let cb = q.new_command_buffer();
        let e = cb.new_compute_command_encoder();
        for _ in 0..n {
            enc3(e, fused, c);
        }
        e.end_encoding();
        let t = std::time::Instant::now();
        cb.commit();
        cb.wait_until_completed();
        assert!(
            cb.status() != MTLCommandBufferStatus::Error,
            "command buffer error"
        );
        t.elapsed().as_secs_f64()
    };
    for &c in cnts {
        unsafe {
            *(ctl.contents() as *mut u32) = (4 * c - 3) as u32;
        }
        run3(false, c, 1);
        run3(true, c, 1);
        let rdf = |b: &Buffer, o: usize, n: usize| unsafe {
            std::slice::from_raw_parts((b.contents() as *const u32).add(o), n).to_vec()
        };
        let same = (0..3).all(|t| {
            let ct = (4 * c - 3 + t + 1) / 4;
            rdf(&sa, t * scw, ct) == rdf(&sb, t * scw, ct)
        });
        let tm3 = |f: bool| {
            run3(f, c, 13);
            (0..7).map(|_| run3(f, c, 13)).fold(f64::INFINITY, f64::min) / 13.0 * 1e6
        };
        let (t3, tf) = (tm3(false), tm3(true));
        println!("ixbench cnt {c} M=3 score: fused == 3 x single {} | us per layer: 3 x k_ix_score {t3:.1}, k_ix_score_m {tf:.1}", if same { "OK" } else { "MISMATCH" });
    }
    for &c in cnts {
        unsafe {
            *(ctl.contents() as *mut u32) = (4 * c - 1) as u32;
        }
        let k3 = pt3.is_some() && c <= 8192;
        let ks: Vec<u8> = if k3 { vec![0, 1, 2, 3] } else { vec![0, 1, 2] };
        run(&ks, c, 1);
        let scv: Vec<f32> =
            unsafe { std::slice::from_raw_parts(sc.contents() as *const f32, c).to_vec() };
        let want = cpu(&scv);
        let (g1, g2, g3) = (rd(&s1, 512), rd(&s2, 512), rd(&s3, 512));
        // heavy ties (13 distinct values incl. 0): the threshold value spans many blocks
        let tv: Vec<f32> = (0..c)
            .map(|b| ((b as u64 * 2654435761) % 13) as f32 * 0.25)
            .collect();
        unsafe {
            std::ptr::copy_nonoverlapping(tv.as_ptr(), sc.contents() as *mut f32, c);
        }
        run(&ks[1..], c, 1);
        let tw = cpu(&tv);
        let (t1, t2, t3) = (rd(&s1, 512), rd(&s2, 512), rd(&s3, 512));
        run(&[0], c, 1);
        let tm = |ks: &[u8]| {
            run(ks, c, 13);
            (0..7).map(|_| run(ks, c, 13)).fold(f64::INFINITY, f64::min) / 13.0 * 1e6
        };
        let (ts, t1t, t2t, wall0) = (tm(&[0]), tm(&[1]), tm(&[2]), tm(&[]));
        let ok = |a: &Vec<u32>, b: &Vec<u32>| if a == b { "OK" } else { "MISMATCH" };
        let t3s = if k3 {
            // grid 6 (one dispatch = an M = 6 step's six selects): ctl 4c - 6 makes row 5 the cnt-c select (= the single dispatch)
            unsafe {
                *(ctl.contents() as *mut u32) = (4 * c - 6) as u32;
            }
            run(&[4], c, 1);
            let g6 = unsafe {
                std::slice::from_raw_parts((s6.contents() as *const u32).add(5 * 512), 512).to_vec()
            };
            let (t6, t36) = (tm(&[4]), tm(&[3, 3, 3, 3, 3, 3]));
            unsafe {
                *(ctl.contents() as *mut u32) = (4 * c - 1) as u32;
            }
            format!(" topk3 {} {} {:.1} us | grid6 row5 {} : 1 x grid6 {t6:.1} us vs 6 x topk3 {t36:.1} us", ok(&g3, &want), ok(&t3, &tw), tm(&[3]), ok(&g6, &want))
        } else {
            String::new()
        };
        println!("ixbench cnt {c} (pos {}): random scores topk {} topk2 {} | ties topk {} topk2 {} | us/dispatch: score {:.1} topk {:.1} topk2 {:.1} (empty cb {:.1}, /13) |{t3s}",
            4 * c - 1, ok(&g1, &want), ok(&g2, &want), ok(&t1, &tw), ok(&t2, &tw), ts, t1t, t2t, wall0);
    }
}
