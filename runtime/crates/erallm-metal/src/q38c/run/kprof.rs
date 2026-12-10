use super::*;

impl Model {
    /// per-dispatch GPU time in the real token sequence (teacher-forced, real routing): every dispatch in its own
    /// timestamped encoder (adds a few us of encoder boundary per dispatch; compare kernels relative to each other).
    /// `mt`: profile the MTP verify step instead (M = 2 [ids[i], ids[i+1]] + mixer + 2 lmh38 + MTP M=2 + 2 lmh38 + accept)
    pub fn kprof(&self, ids: &[u32], warm: usize, mt: Option<&crate::mtp::Mtp>) {
        use std::collections::HashMap;
        // R71 Q38_KPROF_CTX=L: positions 0 .. L - 1 prefilled unprofiled (gen_x, the zero-sync M = 1 pipeline), then the
        // profiled steps at L .. (the long-context per-kernel view: QSA / ix_score / GDN at context L)
        let l0: usize = std::env::var("Q38_KPROF_CTX")
            .map(|v| v.parse().unwrap())
            .unwrap_or(0);
        assert!(
            l0 + warm + 2 <= ids.len(),
            "Q38_KPROF_CTX={l0}: {} ids",
            ids.len()
        );
        if l0 > 0 {
            let t = Instant::now();
            let _ = self.gen_x(&ids[..l0], 1, 16, 0);
            println!(
                "kprof: context {l0} prefilled in {:.1} s",
                t.elapsed().as_secs_f64()
            );
        } else {
            eng::reset(&self.s, &self.layers);
        }
        put(&self.s.toks, 0, ids);
        let (mut c0, mut g0, mut c1, mut g1) = (0u64, 0u64, 0u64, 0u64);
        self.dev.sample_timestamps(&mut c0, &mut g0);
        let mut raw: Vec<(Vec<String>, Vec<u64>)> = vec![];
        for i in l0..ids.len() - 1 {
            metal::objc::rc::autoreleasepool(|| {
                eng::gather(&self.ng, &self.s, ids, i);
                let cb = self.q.new_command_buffer();
                let pf = eng::Prof::new(
                    &self.dev,
                    cb,
                    std::env::var("Q38_KPROF_CAP")
                        .map(|v| v.parse().unwrap())
                        .unwrap_or(4096),
                );
                let en = Enc::new_prof(&self.k, &pf);
                if let (Some(mt), Some(l)) = (mt, &self.lmh) {
                    // Q38_KPROF_M=2 | 3 | 4..MMAX (M > 3: the verify step with lm_head in <= MMAX_LM chunks, then the M = 3 MTP tail)
                    let mm: usize = std::env::var("Q38_KPROF_M")
                        .ok()
                        .and_then(|x| x.parse().ok())
                        .filter(|&m| (2..=eng::MMAX).contains(&m))
                        .unwrap_or(2);
                    let m3 = mm >= 3;
                    let st = eng::St { m: mm, c: i };
                    // R73-2 Q38_KPROF_QSAG=g0,g1,..: step k runs the QSA attention variant g[k % n] (0 = per-token k_attn_step_qsa)
                    if let Ok(l) = std::env::var("Q38_KPROF_QSAG") {
                        let g: Vec<usize> = l.split(',').map(|x| x.parse().unwrap()).collect();
                        crate::qsa::qsa_g_set(g[(i - l0) % g.len()]);
                    }
                    for j in 1..mm {
                        if i + j < ids.len() - 1 {
                            eng::gather(&self.ng, &self.s, ids, i + j);
                        }
                    }
                    // Q38_KPROF_W=w (M > 3): the R51 S2 masked step at active M = w (the Q38_MTP_DYN / PLD_DYN cost table)
                    if let Some(w) = std::env::var("Q38_KPROF_W")
                        .ok()
                        .and_then(|x| x.parse::<u32>().ok())
                        .filter(|_| mm > 3)
                    {
                        unsafe {
                            *(self.s.ctl.contents() as *mut u32).add(i * eng::CTLW + 3) = w;
                        }
                        en.mact((&self.s.ctl, (4 * eng::CTLW * i) as u64));
                    }
                    en.embed_st(&self.s, &self.hd, st);
                    for ly in &self.layers {
                        en.step(&self.s, ly, st, i);
                    }
                    en.mixer_m(&self.s, &self.hd, mm);
                    let mcfg = crate::model_cfg::global_cfg();
                    let xo: Vec<u64> = (0..mm as u64).map(|t| 4 * mcfg.d as u64 * t).collect();
                    let oo: Vec<u64> = (0..mm as u64).map(|t| 4 * t).collect();
                    for (ci, (xc, oc)) in xo
                        .chunks(crate::lmf1::mmax_lm())
                        .zip(oo.chunks(crate::lmf1::mmax_lm()))
                        .enumerate()
                    {
                        let c0 = ci * crate::lmf1::mmax_lm();
                        let gf = |t: usize, x: usize| {
                            if t == usize::MAX {
                                if c0 == 0 && en.dual_on(mm) {
                                    en.gate_lo(x, 1)
                                } else {
                                    None
                                }
                            } else {
                                en.ia_gate(c0 + t, x, 1)
                            }
                        };
                        l.encode_mg(
                            en.encoder(),
                            &self.s.mixed,
                            xc,
                            &self.s.lg,
                            oc,
                            Some((&en.kern().ia, &gf)),
                        );
                    }
                    en.tag_set(Some("X:"));
                    mt.encode_st(&en, &self.s, &self.hd, (&self.s.lg, 0), st, i);
                    en.run(
                        if m3 { "k_mtp_sel3" } else { "k_mtp_sel" },
                        &[
                            (&self.s.ctl, (4 * eng::CTLW * i) as u64),
                            (&self.s.toks, 0),
                            (&self.s.lg, 0),
                            (&self.s.h, 0),
                        ],
                        mcfg.h_tgs256(),
                        256,
                    );
                    mt.mixer(&en, &self.s, 1);
                    l.encode(en.encoder(), &self.s.mixed, 0, &self.s.lg, 12);
                    if m3 {
                        en.tag_set(Some("C:"));
                        mt.encode_st(
                            &en,
                            &self.s,
                            &self.hd,
                            (&self.s.lg, 12),
                            eng::St { m: 1, c: i + 1 },
                            i + 1,
                        );
                        mt.mixer(&en, &self.s, 1);
                        l.encode(en.encoder(), &self.s.mixed, 0, &self.s.lg, 16);
                    }
                    en.tag_set(None);
                } else {
                    en.embed(&self.s, &self.hd, i);
                    for ly in &self.layers {
                        en.layer(&self.s, ly, i, i % nslot());
                    }
                    en.mixer(&self.s, &self.hd);
                    en.logits(&self.s, &self.hd);
                }
                en.finish();
                let n = pf.count();
                let dst = self
                    .dev
                    .new_buffer((16 * n) as u64, MTLResourceOptions::StorageModeShared);
                pf.resolve(cb, n, &dst);
                cb.commit();
                eng::cb_wait(cb);
                if let Some(m) = &self.k.mega {
                    m.check();
                }
                // R73-2 Q38_KPROF_DUMP=<file>: append each step's final hidden rows (mixed, M x D f32) for bitwise A/B
                if let Ok(f) = std::env::var("Q38_KPROF_DUMP") {
                    let mm = if mt.is_some() {
                        std::env::var("Q38_KPROF_M")
                            .ok()
                            .and_then(|x| x.parse::<usize>().ok())
                            .filter(|&m| (2..=eng::MMAX).contains(&m))
                            .unwrap_or(2)
                    } else {
                        1
                    };
                    let d = crate::model_cfg::global_cfg().d;
                    use std::io::Write;
                    let mut o = std::fs::OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(&f)
                        .unwrap();
                    o.write_all(unsafe {
                        std::slice::from_raw_parts(self.s.mixed.contents() as *const u8, 4 * mm * d)
                    })
                    .unwrap();
                }
                if i >= l0 + warm {
                    raw.push((pf.names.borrow().clone(), slice::<u64>(&dst, 2 * n)));
                }
                // Q38_F3D_STAT=1: the last MoE layer's f3d plan (U experts, c histogram)
                if std::env::var("Q38_F3D_STAT").is_ok() && i >= l0 + warm {
                    let f = slice::<u32>(&self.s.fd, crate::moe_f3d::FD_U32);
                    let u = f[0] as usize;
                    let mut h = [0usize; 7];
                    for r in 0..u {
                        h[f[crate::moe_f3d::UC + r] as usize] += 1;
                    }
                    println!("f3dstat U {u} c-hist {:?}", &h[1..]);
                }
            });
        }
        self.dev.sample_timestamps(&mut c1, &mut g1);
        kprof_report(&raw, warm, (c1 - c0) as f64 / (g1 - g0) as f64 / 1e3);
    }
}

fn kprof_report(raw: &[(Vec<String>, Vec<u64>)], warm: usize, r: f64) {
    {
        use std::collections::HashMap;
        let nt = raw.len() as f64;
        let mut agg: HashMap<String, (f64, usize)> = HashMap::new();
        // A dispatch whose encoder recorded no timestamps resolves to 0 / MTLCounterErrorValue (u64::MAX) or end < start: skip it in busy / span and
        // list it, instead of letting a 0 end sample turn the span into -(GPU ticks since boot).
        let mut bad: HashMap<String, usize> = HashMap::new();
        let (mut busy, mut span, mut nbad) = (0f64, 0f64, 0usize);
        for (names, t) in raw {
            let (mut lo, mut hi) = (u64::MAX, 0u64);
            for (j, nm) in names.iter().enumerate() {
                let (t0, t1) = (t[2 * j], t[2 * j + 1]);
                if t0 == 0 || t0 == u64::MAX || t1 == u64::MAX || t1 < t0 {
                    nbad += 1;
                    *bad.entry(nm.clone()).or_default() += 1;
                    continue;
                }
                lo = lo.min(t0);
                hi = hi.max(t1);
                let d = (t1 - t0) as f64 * r;
                busy += d;
                let a = agg.entry(nm.clone()).or_default();
                a.0 += d;
                a.1 += 1;
            }
            if hi > lo {
                span += (hi - lo) as f64 * r;
            }
        }
        let mut v: Vec<_> = agg.into_iter().collect();
        v.sort_by(|a, b| b.1 .0.partial_cmp(&a.1 .0).unwrap());
        println!("kprof: {} tokens (after {warm} warm-up), {:.0} us/token GPU span (first valid start .. last valid end), {:.0} us/token inside dispatches ({} dispatches/token; kprof encoders, not wall clock)",
            raw.len(), span / nt, busy / nt, raw[0].0.len());
        if nbad > 0 {
            let mut b: Vec<_> = bad.into_iter().collect();
            b.sort_by(|x, y| y.1.cmp(&x.1).then_with(|| x.0.cmp(&y.0)));
            println!("kprof: {nbad} dispatch samples without valid timestamps excluded ({:.1}/token): {:?}", nbad as f64 / nt, &b[..b.len().min(12)]);
        }
        println!(
            "  {:<22} {:>9} {:>11} {:>12} {:>6}",
            "kernel", "calls/tok", "us/call", "us/token", "share"
        );
        for (nm, (t, c)) in v {
            println!(
                "  {:<22} {:>9.0} {:>11.2} {:>12.1} {:>5.1}%",
                nm,
                c as f64 / nt,
                t / c as f64,
                t / nt,
                100.0 * t / busy.max(1e-30)
            );
        }
    }
}
