use super::*;

/// R72 `q38c embchk <out.f32>`: k_embed (st::emb_bits 4 | 8-bit) rows of the Q38_IDS tokens (u32 file, at most
/// Q38_EMBCHK_N = 256) -> <out.f32> [n][2560] for the MLX dequantize reference (embchk.py)
pub fn embchk(store: &Store, out: &str) {
    let dev = Device::system_default().unwrap();
    let q = dev.new_command_queue();
    let _ = eng::read_cfg(store);
    let d = crate::model_cfg::global_cfg().d;
    let ld = Loader::new(store);
    let k = Kern::new(&dev);
    let s = Scr::new(&dev);
    let hd = eng::load_head(&dev, &ld);
    let ids: Vec<u32> = std::fs::read(std::env::var("Q38_IDS").expect("Q38_IDS"))
        .unwrap()
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let n = ids.len().min(
        std::env::var("Q38_EMBCHK_N")
            .map(|v| v.parse().unwrap())
            .unwrap_or(256),
    );
    put(&s.toks, 0, &ids[..n]);
    let mut o: Vec<f32> = Vec::with_capacity(n * d);
    for t in 0..n {
        let cb = q.new_command_buffer();
        let e = cb.new_compute_command_encoder();
        Enc::new(e, &k).embed(&s, &hd, t);
        e.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        o.extend_from_slice(&slice::<f32>(&s.h, d));
    }
    std::fs::write(out, unsafe {
        std::slice::from_raw_parts(o.as_ptr() as *const u8, 4 * o.len())
    })
    .unwrap();
    println!(
        "embchk: {n} rows ({}-bit embed_tokens) -> {out}",
        crate::st::emb_bits()
    );
}

/// whole decoder layer `l` through the engine's own encode path, T decode steps from an empty state vs q4ref.layer_forward
/// (big/ref/layer_ref.py). PLE layer: also checks the host n-gram row ids; with ids: also the embedding (bit-exact).
pub fn layer(store: &Store, l: usize) {
    let dev = Device::system_default().unwrap();
    let q = dev.new_command_queue();
    let cfg = eng::read_cfg(store);
    let mcfg = crate::model_cfg::global_cfg();
    let (h_dim, topk) = (mcfg.h(), mcfg.topk);
    let ld = Loader::new(store);
    let t0 = Instant::now();
    let ly = eng::load_layer(&dev, &ld, l, &cfg);
    eng::sep_convert(&dev, &q, &[&ly]);
    let mut k = Kern::new(&dev);
    if mega_on() {
        k.mega = Some(crate::mega::Mega::new(&dev, std::slice::from_ref(&ly)));
    }
    let s = Scr::new(&dev);
    eprintln!(
        "layer {l} packed ({:.2} GB arena) + kernels in {:.1}s",
        ly.a.length() as f64 / 1e9,
        t0.elapsed().as_secs_f64()
    );
    let ng = ly.ple.as_ref().map(|_| eng::ngram(store, &cfg));
    if let Some(sp) = ng.as_ref().map(|n| &n.trellis) {
        k.bind_q4ples1(&dev, sp);
    }
    if let Ok(n) = std::env::var("Q38_LTIME") {
        layer_time(&q, &k, &s, &ly, n.parse().unwrap());
        return;
    }
    let d = format!("{}/layer{l}", data_dir());
    let hin = read_f32(&format!("{d}_h.f32"));
    let tsteps = hin.len() / h_dim;
    let ids: Option<Vec<u32>> = std::fs::read(format!("{d}_ids.u32")).ok().map(|b| {
        b.chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    });
    if let Some(ids) = &ids {
        // embedding check (k_embed) against the dumped h0, bit-exact expected
        let hd = eng::load_head(&dev, &ld);
        put(&s.toks, 0, ids);
        let mut worst = 0f32;
        for t in 0..tsteps {
            let cb = q.new_command_buffer();
            let e = cb.new_compute_command_encoder();
            Enc::new(e, &k).embed(&s, &hd, t);
            e.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            worst = worst.max(maxerr(
                &slice::<f32>(&s.h, h_dim),
                &hin[t * h_dim..(t + 1) * h_dim],
            ));
        }
        println!("embed (k_embed, {tsteps} tokens) vs MLX dequantize: max abs err {worst:.3e}");
    }
    if let (Some(ng), Some(ids)) = (&ng, &ids) {
        let want: Vec<i64> = std::fs::read(format!("{d}_ngram_rows.i64"))
            .unwrap()
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let mut bad = 0;
        for t in 0..tsteps {
            let r = eng::gather(ng, &s, ids, t);
            for j in 0..16 {
                if r[j] != want[t * 16 + j] {
                    bad += 1
                }
            }
        }
        println!("PLE n-gram row ids (host hash, EOS-aware history; EOS at positions {:?}): {bad}/{} mismatches vs q4ref.ngram_indices",
            ids.iter().enumerate().filter(|(_, &x)| x == 248044).map(|(i, _)| i).collect::<Vec<_>>(), tsteps * 16);
    }
    let (r32, r16) = (
        read_f32(&format!("{d}_f32_y.f32")),
        read_f32(&format!("{d}_bf16_y.f32")),
    );
    println!(
        "layer {l} ({}{}) decode steps vs MLX q4ref.layer_forward:",
        cfg["layer_types"][l].as_str().unwrap(),
        if ly.ple.is_some() { " + PLE" } else { "" }
    );
    for t in 0..tsteps {
        put(&s.h, 0, &hin[t * h_dim..(t + 1) * h_dim]);
        if let (Some(ng), Some(ids)) = (&ng, &ids) {
            eng::gather(ng, &s, ids, t);
        }
        let cb = q.new_command_buffer();
        let e = cb.new_compute_command_encoder();
        Enc::new(e, &k).layer(&s, &ly, t, t);
        e.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        if let Some(m) = &k.mega {
            m.check();
        }
        let h = slice::<f32>(&s.h, h_dim);
        let eids: Vec<u32> = slice(&s.eid, topk);
        println!("  step {t:2}: max abs err vs fp32 oracle {:.3e} | vs MLX bf16 {:.3e} | max |h| {:.3} | experts {eids:?}",
            maxerr(&h, &r32[t * h_dim..]), maxerr(&h, &r16[t * h_dim..]), r32[t * h_dim..(t + 1) * h_dim].iter().fold(0f32, |m, x| m.max(x.abs())));
    }
}

/// B1 check (MTP verify plumbing), one layer with the dumped inputs of `q38c layer L`:
///   ref: T chained M = 1 steps;  A: M = 2 steps (pairs, all accepted) must reproduce ref bit for bit;
///   B: a pattern of rejected M = 2 steps (token 1 = a wrong input, resume from the token-0 checkpoint), accepted pairs
///      and M = 1 steps; every real token's output must equal ref bit for bit (GDN S / conv rollback, KV rewrite, PLE ring).
pub fn m2check(store: &Store, l: usize) {
    let dev = Device::system_default().unwrap();
    let q = dev.new_command_queue();
    let cfg = eng::read_cfg(store);
    let h_dim = crate::model_cfg::global_cfg().h();
    let ld = Loader::new(store);
    let ly = eng::load_layer(&dev, &ld, l, &cfg);
    eng::sep_convert(&dev, &q, &[&ly]);
    let mut k = Kern::new(&dev);
    let s = Scr::new(&dev);
    let d = format!("{}/layer{l}", data_dir());
    let hin = read_f32(&format!("{d}_h.f32"));
    let tn = hin.len() / h_dim;
    let _ng_keep = if ly.ple.is_some() {
        let ids: Vec<u32> = std::fs::read(format!("{d}_ids.u32"))
            .unwrap()
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let ng = eng::ngram(store, &cfg);
        k.bind_q4ples1(&dev, &ng.trellis);
        for t in 0..tn {
            eng::gather(&ng, &s, &ids, t);
        }
        Some(ng)
    } else {
        None
    };
    let lys = std::slice::from_ref(&ly);
    let x = |t: usize| &hin[t * h_dim..(t + 1) * h_dim];
    let step = |inp: &[&[f32]], c: usize, pos: usize, acc: bool| -> Vec<Vec<f32>> {
        s.set_ctl(c, pos, acc);
        for (t, v) in inp.iter().enumerate() {
            put(&s.h, t * h_dim, v);
        }
        let cb = q.new_command_buffer();
        let e = cb.new_compute_command_encoder();
        Enc::new(e, &k).step(&s, &ly, eng::St { m: inp.len(), c }, pos);
        e.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        assert!(
            cb.status() != MTLCommandBufferStatus::Error,
            "command buffer error"
        );
        let h = slice::<f32>(&s.h, inp.len() * h_dim);
        (0..inp.len())
            .map(|t| h[t * h_dim..(t + 1) * h_dim].to_vec())
            .collect()
    };
    let cmp = |got: &[f32], want: &[f32]| -> (usize, f32) {
        (
            got.iter()
                .zip(want)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count(),
            maxerr(got, want),
        )
    };
    eng::reset(&s, lys);
    let rf: Vec<Vec<f32>> = (0..tn)
        .map(|t| step(&[x(t)], t, t, true).remove(0))
        .collect();
    println!(
        "m2check layer {l} ({} steps, {}): reference = {tn} chained M=1 steps",
        tn,
        cfg["layer_types"][l].as_str().unwrap()
    );
    // Q38_M2_SAVE / Q38_M2_CMP=<file>: store / compare the M=1 reference outputs (A/B of kernel variants on one layer)
    if let Ok(f) = std::env::var("Q38_M2_SAVE") {
        let v: Vec<f32> = rf.concat();
        std::fs::write(&f, unsafe {
            std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4)
        })
        .unwrap();
    }
    if let Ok(f) = std::env::var("Q38_M2_CMP") {
        let o = read_f32(&f);
        let v: Vec<f32> = rf.concat();
        let (mut me, mut mx) = (0f32, 0f32);
        for (a, b) in v.iter().zip(&o) {
            me = me.max((a - b).abs());
            mx = mx.max(b.abs());
        }
        println!(
            "  vs {f}: max abs diff {me:.3e} (max |ref| {mx:.3e}, rel {:.2e})",
            me / mx
        );
    }
    let mut bad = 0usize;
    // A: accepted pairs
    eng::reset(&s, lys);
    let mut line = String::new();
    for c in 0..tn / 2 {
        let o = step(&[x(2 * c), x(2 * c + 1)], c, 2 * c, true);
        for t in 0..2 {
            let (n, e) = cmp(&o[t], &rf[2 * c + t]);
            bad += n;
            line += &format!(" p{}:{n}/{e:.0e}", 2 * c + t);
        }
    }
    println!("  A (M=2 pairs, accepted): differing elements / max err per position:{line}");
    // B: R = rejected M=2 (token 1 wrong), A = accepted pair, 1 = M=1 step
    eng::reset(&s, lys);
    // Q38_M2_NEG=1: negative control (ignore the rejection: resume from the final state) -> must FAIL
    let neg = std::env::var("Q38_M2_NEG").is_ok();
    let pat = b"RRA1R1AAR1RA";
    let (mut pos, mut c, mut acc) = (0usize, 0usize, true);
    let mut line = String::new();
    while pos < tn {
        let kind = if pos + 1 >= tn {
            b'1'
        } else {
            pat[c % pat.len()]
        };
        match kind {
            b'R' => {
                let o = step(&[x(pos), x((pos + 7) % tn)], c, pos, acc);
                let (n, e) = cmp(&o[0], &rf[pos]);
                bad += n;
                line += &format!(" R@{pos}:{n}/{e:.0e}");
                pos += 1;
                acc = neg;
            }
            b'A' => {
                let o = step(&[x(pos), x(pos + 1)], c, pos, acc);
                for t in 0..2 {
                    let (n, e) = cmp(&o[t], &rf[pos + t]);
                    bad += n;
                    line += &format!(" A@{}:{n}/{e:.0e}", pos + t);
                }
                pos += 2;
                acc = true;
            }
            _ => {
                let o = step(&[x(pos)], c, pos, acc);
                let (n, e) = cmp(&o[0], &rf[pos]);
                bad += n;
                line += &format!(" 1@{pos}:{n}/{e:.0e}");
                pos += 1;
                acc = true;
            }
        }
        c += 1;
    }
    println!(
        "  B (rollback pattern {}):{line}",
        std::str::from_utf8(pat).unwrap()
    );
    if eng::MMAX >= 3 && std::env::var("Q38_GDN").map(|v| v != "r1").unwrap_or(true) {
        // C: M = 3 steps only: T = all 3 kept, U = 2 kept (token 2 wrong), V = 1 kept (tokens 1, 2 wrong)
        let step3 = |inp: &[&[f32]], c: usize, pos: usize, v: u32| -> Vec<Vec<f32>> {
            s.set_ctl_v(c, pos, v);
            for (t, x) in inp.iter().enumerate() {
                put(&s.h, t * h_dim, x);
            }
            let cb = q.new_command_buffer();
            let e = cb.new_compute_command_encoder();
            Enc::new(e, &k).step(&s, &ly, eng::St { m: inp.len(), c }, pos);
            e.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            assert!(
                cb.status() != MTLCommandBufferStatus::Error,
                "command buffer error"
            );
            let h = slice::<f32>(&s.h, inp.len() * h_dim);
            (0..inp.len())
                .map(|t| h[t * h_dim..(t + 1) * h_dim].to_vec())
                .collect()
        };
        eng::reset(&s, lys);
        let pat = b"TUVTVUUTVVTU";
        let (mut pos, mut c, mut v) = (0usize, 0usize, 1u32);
        let mut line = String::new();
        while pos + 3 <= tn {
            let kind = pat[c % pat.len()];
            let keep = match kind {
                b'T' => 3,
                b'U' => 2,
                _ => 1,
            };
            let inp: Vec<&[f32]> = (0..3)
                .map(|t| {
                    if t < keep {
                        x(pos + t)
                    } else {
                        x((pos + 7 + t) % tn)
                    }
                })
                .collect();
            let o = step3(&inp, c, pos, v);
            for t in 0..keep {
                let (n, e) = cmp(&o[t], &rf[pos + t]);
                bad += n;
                line += &format!(" {}@{}:{n}/{e:.0e}", kind as char, pos + t);
            }
            pos += keep;
            v = if crate::gdnw::dc_on() && std::env::var("Q38_M2_NEG3").is_err() {
                3 + keep as u32
            } else {
                match keep {
                    3 => 1,
                    2 => 2,
                    _ => 0,
                }
            };
            c += 1;
        }
        println!(
            "  C (M=3 pattern {}):{line}",
            std::str::from_utf8(pat).unwrap()
        );
    }
    println!(
        "m2check layer {l}: {}",
        if bad == 0 {
            "PASS (bit-exact)".to_string()
        } else {
            format!("FAIL ({bad} differing elements)")
        }
    );
}

/// B2 smoke (head + MTP layer only, fits --metal-smoke): MTP M=2 vs two chained M=1 MTP steps (mixer output and lmh38
/// drafts bit-exact), then k_accept on both branches.
pub fn mtpsmoke(store: &Store) {
    let dev = Device::system_default().unwrap();
    let q = dev.new_command_queue();
    let _ = eng::read_cfg(store);
    let mcfg = crate::model_cfg::global_cfg();
    let (d, h_dim) = (mcfg.d, mcfg.h());
    let ld = Loader::new(store);
    let hd = eng::load_head(&dev, &ld);
    let mt = crate::mtp::Mtp::new(&dev, &ld);
    let k = Kern::new(&dev);
    let s = Scr::new(&dev);
    let lmh = lmh_pruned(&dev, &hd, &k, &store.dir).expect("lmh38");
    let mut x = 0x2545F4914F6CDD1Du64;
    let mut rnd = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        ((x >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32 * 0.3
    };
    let hin: Vec<f32> = (0..2 * h_dim).map(|_| rnd()).collect();
    let src = [9707u32, 1879];
    let sp = dev.new_buffer(64, MTLResourceOptions::StorageModeShared);
    let lys = std::slice::from_ref(&mt.layer);
    let run = |f: &dyn Fn(&ComputeCommandEncoderRef)| {
        let cb = q.new_command_buffer();
        let e = cb.new_compute_command_encoder();
        f(e);
        e.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        assert!(
            cb.status() != MTLCommandBufferStatus::Error,
            "command buffer error"
        );
    };
    // reference: two M=1 MTP steps (positions 0, 1)
    eng::reset(&s, lys);
    put(&sp, 0, &src);
    let mut rm = vec![];
    let mut rd = vec![];
    for j in 0..2 {
        put(&s.h, 0, &hin[j * h_dim..(j + 1) * h_dim]);
        run(&|e| {
            let en = Enc::new(e, &k);
            mt.encode_st(&en, &s, &hd, (&sp, 4 * j as u64), eng::St { m: 1, c: j }, j);
            mt.mixer(&en, &s, 1);
            lmh.encode(e, &s.mixed, 0, &sp, 8 + 4 * j as u64);
        });
        rm.push(slice::<f32>(&s.mixed, d));
        rd.push(slice::<u32>(&sp, 4)[2 + j]);
    }
    eng::reset(&s, lys);
    put(&s.h, 0, &hin);
    put(&sp, 0, &[src[0], src[1], 0, 0]);
    run(&|e| {
        let en = Enc::new(e, &k);
        mt.encode_st(&en, &s, &hd, (&sp, 0), eng::St { m: 2, c: 0 }, 0);
        mt.mixer(&en, &s, 2);
        lmh.encode_m(e, &s.mixed, &[0, 4 * d as u64], &sp, &[8, 12]);
    });
    let mm = slice::<f32>(&s.mixed, 2 * d);
    let md = slice::<u32>(&sp, 4);
    let nd: Vec<usize> = (0..2)
        .map(|j| {
            mm[j * d..(j + 1) * d]
                .iter()
                .zip(&rm[j])
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count()
        })
        .collect();
    println!("mtpsmoke: MTP M=2 vs 2 x M=1: mixer differing elements {nd:?}, drafts M=2 {:?} vs M=1 {rd:?} -> {}", &md[2..4],
        if nd == [0, 0] && md[2..4] == rd[..] { "PASS (bit-exact)" } else { "FAIL" });
    // k_accept: step c = 5 at pos 10, draft toks[11] = 77
    let mut ok = true;
    for (g0, want) in [
        (77u32, (12u32, 1u32, [77u32, 300, 400])),
        (78, (11, 0, [78, 400, 0])),
    ] {
        let lg = dev.new_buffer(16, MTLResourceOptions::StorageModeShared);
        put(&s.toks, 10, &[5u32, 77, 0, 0]);
        s.set_ctl(5, 10, true);
        s.set_ctl(6, 0, true);
        put(&sp, 0, &[g0, 300, 400, 401]);
        run(&|e| {
            Enc::new(e, &k).run(
                "k_accept",
                &[
                    (&s.ctl, (4 * eng::CTLW * 5) as u64),
                    (&s.toks, 0),
                    (&sp, 0),
                    (&lg, 0),
                ],
                1,
                32,
            )
        });
        let c6 = slice::<u32>(&s.ctl, 7 * eng::CTLW);
        let t = slice::<u32>(&s.toks, 14);
        let got = (
            c6[6 * eng::CTLW],
            c6[6 * eng::CTLW + 1],
            [t[11], t[12], t[13]],
        );
        println!(
            "k_accept g0={g0}: ctl[6] = (pos {}, acc {}), toks[11..14] = {:?}, emitted {}",
            got.0,
            got.1,
            got.2,
            slice::<u32>(&lg, 1)[0]
        );
        ok &= got == want;
    }
    println!("k_accept: {}", if ok { "PASS" } else { "FAIL" });
}

/// Q38_LTIME=n: GPU time of one layer step (n encodes at pos 3 in one command buffer, median of 7)
fn layer_time(q: &CommandQueue, k: &Kern, s: &Scr, ly: &Layer, n: usize) {
    let mut ts = vec![];
    for _ in 0..7 {
        let cb = q.new_command_buffer();
        let e = cb.new_compute_command_encoder();
        let m: usize = std::env::var("Q38_LTIME_M")
            .map(|v| v.parse().unwrap())
            .unwrap_or(1);
        for _ in 0..n {
            Enc::new(e, k).step(s, ly, eng::St { m, c: 3 }, 3);
        }
        e.end_encoding();
        let t = Instant::now();
        cb.commit();
        cb.wait_until_completed();
        ts.push(t.elapsed().as_secs_f64());
    }
    ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!("layer {} step (M={}): {:.1} us (median of 7 x {n} encodes in one cb; Q38_MEGA={} Q38_MSKIP={} Q38_SKIP={})", ly.idx, std::env::var("Q38_LTIME_M").unwrap_or("1".into()), ts[3] * 1e6 / n as f64,
        mega_on() as u8, std::env::var("Q38_MSKIP").unwrap_or_default(), std::env::var("Q38_SKIP").unwrap_or_default());
}

/// final mixer + lm_head vs big/ref/head_ref.py (input: the 4 real layer-0 outputs)
pub fn head(store: &Store) {
    let dev = Device::system_default().unwrap();
    let q = dev.new_command_queue();
    let _ = eng::read_cfg(store);
    let mcfg = crate::model_cfg::global_cfg();
    let (d, h_dim, v) = (mcfg.d, mcfg.h(), mcfg.vocab);
    let ld = Loader::new(store);
    let hd = eng::load_head(&dev, &ld);
    let k = Kern::new(&dev);
    let s = Scr::new(&dev);
    let hin = read_f32(&format!("{}/layer0_f32_y.f32", data_dir()));
    let (m32, m16, lg32) = (
        read_f32(&format!("{}/head_f32_mixed.f32", data_dir())),
        read_f32(&format!("{}/head_bf16_mixed.f32", data_dir())),
        read_f32(&format!("{}/head_f32_logits.f32", data_dir())),
    );
    let lmh = lmh_pruned(&dev, &hd, &k, &store.dir);
    for t in 0..hin.len() / h_dim {
        put(&s.h, 0, &hin[t * h_dim..(t + 1) * h_dim]);
        let cb = q.new_command_buffer();
        let e = cb.new_compute_command_encoder();
        let en = Enc::new(e, &k);
        en.mixer(&s, &hd);
        en.logits(&s, &hd);
        en.argmax(&s, 0);
        if let Some(lmh) = &lmh {
            lmh.encode(e, &s.mixed, 0, &s.toks, 4);
        }
        e.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        let mixed = slice::<f32>(&s.mixed, d);
        let lg = slice::<f32>(&s.lg, v);
        let rl = &lg32[t * v..(t + 1) * v];
        let ram = rl
            .iter()
            .enumerate()
            .fold((0, f32::MIN), |b, (i, &v)| if v > b.1 { (i, v) } else { b })
            .0;
        let tk: Vec<u32> = slice(&s.toks, 2);
        println!("  row {t}: mixed max abs err vs fp32 {:.3e} (vs bf16 {:.3e}); logits max abs err {:.3e} (max |logit| {:.2}); argmax dense {} pruned {} ref {}",
            maxerr(&mixed, &m32[t * d..]), maxerr(&mixed, &m16[t * d..]), maxerr(&lg, rl), rl.iter().fold(0f32, |m, x| m.max(x.abs())), tk[0],
            if lmh.is_some() { tk[1].to_string() } else { "-".into() }, ram);
    }
}

/// route A check (Q38_DENSE3): every 3-bit matrix of layer `l`, GPU FRT y = W3 x on random x vs the checkpoint's 8-bit W8 x
/// (CPU, f64): rel err = 3-bit quantization noise (a few %) when the export / layout / signs / rotation are consistent
pub fn frtcheck(store: &Store, l: usize) {
    let dev = Device::system_default().unwrap();
    let q = dev.new_command_queue();
    let cfg = eng::read_cfg(store);
    let ld = Loader::new(store);
    let ly = eng::load_layer(&dev, &ld, l, &cfg);
    eng::sep_convert(&dev, &q, &[&ly]);
    let k = Kern::new(&dev);
    let s = Scr::new(&dev);
    let p = format!("{}{l}.", crate::PFX);
    let hc = |w: &str| {
        [
            format!("{p}{w}.input_mix_weight_down"),
            format!("{p}{w}.input_mix_weight_up"),
        ]
    };
    let [had, hau] = hc("attn_hyper_connection");
    let [hmd, hmu] = hc("mlp_hyper_connection");
    let mut mats: Vec<(&eng::M, Vec<String>)> = vec![
        (&ly.ha.down, vec![had]),
        (&ly.ha.up, vec![hau]),
        (&ly.hm.down, vec![hmd]),
        (&ly.hm.up, vec![hmu]),
    ];
    let gproj = crate::model_cfg::global_cfg().gdn_proj();
    match &ly.mix {
        eng::Mix::Gdn { inp, out, .. } => {
            mats.push((
                inp,
                ["qkv", "z", "a", "b"]
                    .iter()
                    .take(if inp.n >= gproj { 4 } else { 2 })
                    .map(|t| format!("{p}linear_attn.in_proj_{t}"))
                    .collect(),
            ));
            mats.push((out, vec![format!("{p}linear_attn.out_proj")]));
        }
        eng::Mix::Attn { inp, out, .. } => {
            mats.push((
                inp,
                ["q", "k", "v"]
                    .iter()
                    .map(|t| format!("{p}self_attn.{t}_proj"))
                    .collect(),
            ));
            mats.push((out, vec![format!("{p}self_attn.o_proj")]));
        }
    }
    mats.push((
        &ly.rsh,
        vec![
            format!("{p}mlp.shared_expert.gate_proj"),
            format!("{p}mlp.shared_expert.up_proj"),
        ],
    ));
    mats.push((&ly.sdn, vec![format!("{p}mlp.shared_expert.down_proj")]));
    let mut z = 0x9E3779B97F4A7C15u64;
    let mut worst = 0f64;
    for (m, parts) in mats {
        if !m.fr {
            println!("{:60} {} bits (not FRT)", parts[0], m.bits);
            continue;
        }
        let x: Vec<f32> = (0..m.k)
            .map(|_| {
                z ^= z << 13;
                z ^= z >> 7;
                z ^= z << 17;
                (z % 20001) as f32 / 10000.0 - 1.0
            })
            .collect();
        let xb = dev.new_buffer_with_data(
            x.as_ptr() as *const _,
            (4 * m.k) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let yb = dev.new_buffer((4 * m.n) as u64, MTLResourceOptions::StorageModeShared);
        let cb = q.new_command_buffer();
        let e = cb.new_compute_command_encoder();
        Enc::new(e, &k).frt(&s, &ly.a, m, (&xb, 0), (&yb, 0), false);
        e.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        let y: Vec<f32> = slice(&yb, m.n);
        let (mut r0, mut num, mut den) = (0usize, 0f64, 0f64);
        for pn in &parts {
            let w = store.qmat(pn, 64);
            assert_eq!((w.k, w.bits), (m.k, 8), "{pn}");
            for r in 0..w.n {
                let mut a = 0f64;
                for j in 0..w.k {
                    a += w.at(r, j) as f64 * x[j] as f64;
                }
                let d = y[r0 + r] as f64 - a;
                num += d * d;
                den += a * a;
            }
            r0 += w.n;
        }
        assert!(r0 <= m.n && m.n - r0 < 128, "{r0} rows vs {}", m.n);
        let re = (num / den).sqrt();
        worst = worst.max(re);
        println!(
            "{:60} N{:6} K{:6}  rel err vs 8-bit {re:.4}",
            parts.join("|").replace(&p, ""),
            m.n,
            m.k
        );
    }
    println!(
        "layer {l}: worst rel err {worst:.4} ({})",
        if worst < 0.7 {
            "consistent: 3-bit noise on uniform random x (~0.2-0.4); a sign / rotation / layout error decorrelates: ~1.41"
        } else {
            "MISMATCH"
        }
    );
}
