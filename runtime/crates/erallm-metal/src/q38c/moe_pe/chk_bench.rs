use super::chk::ChkCfg;
use super::*;
use metal::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn run_gate1_bench(
    dev: &Device,
    q: &CommandQueue,
    nm: &'static str,
    n: usize,
    nc: usize,
    ng: usize,
    ne: usize,
    ks: usize,
    tgs: usize,
    nt: usize,
    nb: usize,
    rtbw: f64,
    rep: usize,
    xb: &Buffer,
    gb: &Buffer,
    ps_ref: &[ComputePipelineState],
    ps_pe: &[ComputePipelineState; 2],
    ps_var: &[(String, ComputePipelineState, bool)],
    cfgs: &[ChkCfg],
    rnd: &mut impl FnMut() -> u64,
    summ: &mut Vec<(&'static str, i32, f64, f64, f64)>,
) {
    let envu = |k: &str, d: usize| {
        std::env::var(k)
            .map(|v| v.parse::<usize>().unwrap())
            .unwrap_or(d)
    };
    let sh = MTLResourceOptions::StorageModeShared;
    let rot: Vec<Vec<u32>> = (0..nb)
        .map(|i| (0..TOPK).map(|j| ((i * TOPK + j) % ne) as u32).collect())
        .collect();
    // routing-weighted sets of the mix: p_e ~ a^(fmt - 3), a by bisection so that sum p_e (fmt + 1/8) = Q38_PE_RTBW
    let fm = &cfgs[3].fm;
    let bw = |a: f64| {
        let w: Vec<f64> = fm.iter().map(|&f| a.powi(f as i32 - 3)).collect();
        let t: f64 = w.iter().sum();
        fm.iter()
            .zip(&w)
            .map(|(&f, w)| (f as f64 + 0.125) * w / t)
            .sum::<f64>()
    };
    let (mut lo, mut hi) = (1e-3f64, 1e3f64);
    for _ in 0..100 {
        let mid = (lo * hi).sqrt();
        if bw(mid) < rtbw {
            lo = mid
        } else {
            hi = mid
        }
    }
    let al = (lo * hi).sqrt();
    let cw: Vec<f64> = {
        let mut a = 0.0;
        fm.iter()
            .map(|&f| {
                a += al.powi(f as i32 - 3);
                a
            })
            .collect()
    };
    let wsets: Vec<Vec<u32>> = (0..nb)
        .map(|_| {
            let mut v: Vec<u32> = vec![];
            while v.len() < TOPK {
                let u = (rnd() >> 11) as f64 / (1u64 << 53) as f64 * cw[ne - 1];
                let e = cw.partition_point(|&c| c < u).min(ne - 1) as u32;
                if !v.contains(&e) {
                    v.push(e);
                }
            }
            v
        })
        .collect();
    let set_bw = |fm: &[u8], ss: &[Vec<u32>]| {
        ss.iter()
            .flatten()
            .map(|&e| fm[e as usize] as f64 + 0.125)
            .sum::<f64>()
            / (ss.len() * TOPK) as f64
    };
    println!("pebench {nm} mixR: a = {al:.4}, model rt_bw {:.4}, sets mean b/w {:.4}; mixU sets mean b/w {:.4}", bw(al), set_bw(fm, &wsets), set_bw(fm, &rot));
    let ebs = |ss: &[Vec<u32>]| -> Vec<Buffer> {
        ss.iter()
            .map(|v| dev.new_buffer_with_data(v.as_ptr() as _, 4 * TOPK as u64, sh))
            .collect()
    };
    let (erot, ew) = (ebs(&rot), ebs(&wsets));
    // MB of weights + scales read per dispatch (mean over the sets)
    let mb = |fm: &[u8], ss: &[Vec<u32>], scb: usize| {
        ss.iter()
            .flatten()
            .map(|&e| {
                (F3::of_planes(fm[e as usize] as usize).rows(nc) * n * 4 + ng * n * scb) as f64
            })
            .sum::<f64>()
            / ss.len() as f64
            / 1e6
    };
    struct Arm<'a> {
        nm: String,
        ps: &'a ComputePipelineState,
        p: &'a Buffer,
        s: &'a Buffer,
        em: Option<&'a Buffer>,
        sets: &'a [Buffer],
        mb: f64,
        cold: Vec<f64>,
        warm: f64,
    }
    let mut arms: Vec<Arm> = vec![];
    for (i, f) in [3u8, 4, 5].into_iter().enumerate() {
        let c = &cfgs[i];
        arms.push(Arm {
            nm: format!("ref{f}"),
            ps: &ps_ref[i],
            p: &c.p,
            s: &c.s16,
            em: None,
            sets: &erot,
            mb: mb(&c.fm, &rot, 2),
            cold: vec![],
            warm: 0.0,
        });
        arms.push(Arm {
            nm: format!("pe16_all{f}"),
            ps: &ps_pe[0],
            p: &c.p,
            s: &c.s16,
            em: Some(&c.em),
            sets: &erot,
            mb: mb(&c.fm, &rot, 2),
            cold: vec![],
            warm: 0.0,
        });
        arms.push(Arm {
            nm: format!("pe8_all{f}"),
            ps: &ps_pe[1],
            p: &c.p,
            s: &c.s8,
            em: Some(&c.em),
            sets: &erot,
            mb: mb(&c.fm, &rot, 1),
            cold: vec![],
            warm: 0.0,
        });
    }
    let c = &cfgs[3];
    for (sn, ss, sb) in [("U", &rot, &erot), ("R", &wsets, &ew)] {
        arms.push(Arm {
            nm: format!("pe16_mix{sn}"),
            ps: &ps_pe[0],
            p: &c.p,
            s: &c.s16,
            em: Some(&c.em),
            sets: sb,
            mb: mb(&c.fm, ss, 2),
            cold: vec![],
            warm: 0.0,
        });
        arms.push(Arm {
            nm: format!("pe8_mix{sn}"),
            ps: &ps_pe[1],
            p: &c.p,
            s: &c.s8,
            em: Some(&c.em),
            sets: sb,
            mb: mb(&c.fm, ss, 1),
            cold: vec![],
            warm: 0.0,
        });
    }
    // R80 variant arms: <prefix>_all{3,4,5} and <prefix>_mix{U,R} (z: format-3 codes run the Zn(3) body; timing only)
    for (pn, ps, sc8) in ps_var {
        let scb = if *sc8 { 1 } else { 2 };
        for (i, f) in [3u8, 4, 5].into_iter().enumerate() {
            let c = &cfgs[i];
            arms.push(Arm {
                nm: format!("{pn}_all{f}"),
                ps,
                p: &c.p,
                s: if *sc8 { &c.s8 } else { &c.s16 },
                em: Some(&c.em),
                sets: &erot,
                mb: mb(&c.fm, &rot, scb),
                cold: vec![],
                warm: 0.0,
            });
        }
        for (sn, ss, sb) in [("U", &rot, &erot), ("R", &wsets, &ew)] {
            arms.push(Arm {
                nm: format!("{pn}_mix{sn}"),
                ps,
                p: &c.p,
                s: if *sc8 { &c.s8 } else { &c.s16 },
                em: Some(&c.em),
                sets: sb,
                mb: mb(&c.fm, ss, scb),
                cold: vec![],
                warm: 0.0,
            });
        }
    }
    // Q38_PE_ARMS=a,b,..: only these arms (bench probes)
    if let Ok(v) = std::env::var("Q38_PE_ARMS") {
        let keep: Vec<&str> = v.split(',').collect();
        arms.retain(|a| keep.contains(&a.nm.as_str()));
    }
    let yb = dev.new_buffer((4 * ks * TOPK * n) as u64, sh);
    let go = |a: &Arm, cold: bool| -> f64 {
        let cb = q.new_command_buffer();
        let e = cb.new_compute_command_encoder();
        e.set_compute_pipeline_state(a.ps);
        for (i, b) in [a.p, a.s, xb, &yb, &a.sets[0], gb].iter().enumerate() {
            e.set_buffer(i as u64, Some(b), 0);
        }
        if let Some(m) = a.em {
            e.set_buffer(6, Some(m), 0);
        }
        for i in 0..nb {
            if cold {
                e.set_buffer(4, Some(&a.sets[i]), 0);
            }
            e.dispatch_thread_groups(
                MTLSize::new(tgs as u64, 1, 1),
                MTLSize::new(nt as u64, 1, 1),
            );
        }
        e.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        // GPU timestamps of the command buffer (excludes host commit / wake-up; other GPU clients still time-slice in)
        use metal::objc::{msg_send, sel, sel_impl};
        let (t0, t1): (f64, f64) =
            unsafe { (msg_send![cb, GPUStartTime], msg_send![cb, GPUEndTime]) };
        (t1 - t0) * 1e6 / nb as f64
    };
    let na = arms.len();
    let rot = envu("Q38_PE_ROT", 3 * rep); // first arm of round 0 (in-process times ramp: rotate it across processes)
    let ord: Vec<usize> = (0..na).map(|i| (i + rot) % na).collect();
    for &i in &ord {
        go(&arms[i], true);
        arms[i].warm = go(&arms[i], false);
    } // ramp + warm
      // Q38_PE_ROUNDS rounds (default 4), alternately forward / reverse; every timed cold run right after an untimed cold
      // ramp of the same arm (R78: alternating GB-sized buffers re-map inside the timed window otherwise, ~3x)
    let nr = envu("Q38_PE_ROUNDS", 8);
    for r in 0..nr {
        let o: Vec<usize> = if r % 2 == 0 {
            ord.clone()
        } else {
            ord.iter().rev().cloned().collect()
        };
        for &i in &o {
            go(&arms[i], true);
            let t = go(&arms[i], true);
            arms[i].cold.push(t);
        }
    }
    for a in &arms {
        let mut v = a.cold.clone();
        v.sort_by(|x, y| x.partial_cmp(y).unwrap());
        let (mn, md) = (v[0], v[v.len() / 2]);
        println!("pebench {nm} {:12} cold min {mn:7.2} med {md:7.2} us ({})  warm {:7.2} us  w/c(min) {:.3}  {:.3} MB -> {:.0} GB/s (min)", a.nm,
                    a.cold.iter().map(|v| format!("{v:.1}")).collect::<Vec<_>>().join(" "), a.warm, a.warm / mn, a.mb, a.mb * 1e3 / mn);
        println!(
            "pejson {{\"proj\":\"{nm}\",\"arm\":\"{}\",\"mb\":{:.4},\"warm\":{:.3},\"cold\":[{}]}}",
            a.nm,
            a.mb,
            a.warm,
            a.cold
                .iter()
                .map(|v| format!("{v:.3}"))
                .collect::<Vec<_>>()
                .join(",")
        );
    }
    if arms.len() < 13 {
        return;
    }
    let cm = |s: &str| {
        let a = arms.iter().find(|a| a.nm == s).unwrap();
        (a.cold.iter().sum::<f64>() / a.cold.len() as f64, a.mb)
    };
    for f in [3, 4, 5] {
        let (r, _) = cm(&format!("ref{f}"));
        let (p16, _) = cm(&format!("pe16_all{f}"));
        let (p8, _) = cm(&format!("pe8_all{f}"));
        println!(
            "pebench {nm} all{f}: pe16 / ref {:.4}  pe8 / ref {:.4}",
            p16 / r,
            p8 / r
        );
        summ.push((nm, f, r, p16, p8));
    }
    let (r4, m4) = cm("ref4");
    for s in ["pe16_mixU", "pe8_mixU", "pe16_mixR", "pe8_mixR"] {
        let (t, m) = cm(s);
        println!(
            "pebench {nm} {s}: {:.0} GB/s vs ref4 {:.0} GB/s ({:.3}x)",
            m * 1e3 / t,
            m4 * 1e3 / r4,
            (m / t) / (m4 / r4)
        );
    }
}
