use super::*;

impl Model {
    pub(crate) fn enc_a(&self, e: &ComputeCommandEncoderRef, i: usize) {
        let en = Enc::new(e, &self.k);
        en.embed(&self.s, &self.hd, i);
        en.layer(&self.s, &self.layers[0], i, i % nslot());
    }
    /// layers 1.. (+ head when `head`: argmax -> toks[i+1]; `logits`: dense logits to s.lg instead)
    pub(crate) fn enc_b(&self, e: &ComputeCommandEncoderRef, i: usize, head: bool, logits: bool) {
        let en = Enc::new(e, &self.k);
        for ly in &self.layers[1..] {
            en.layer(&self.s, ly, i, i % nslot());
        }
        if head || logits {
            en.mixer(&self.s, &self.hd);
            if logits {
                en.logits(&self.s, &self.hd);
            } else if let Some(l) = &self.lmh {
                l.encode(e, &self.s.mixed, 0, &self.s.toks, 4 * (i as u64 + 1));
            } else {
                en.logits(&self.s, &self.hd);
                en.argmax(&self.s, i + 1);
            }
        }
    }

    /// teacher-forced: logits at every position (one command buffer per token, synced; accuracy only).
    /// Returns per position [logp(next), top1 logp, top2 logp, argmax].
    pub fn eval(&self, ids: &[u32]) -> Vec<[f32; 4]> {
        let v = crate::model_cfg::global_cfg().vocab;
        crate::ple::validate_tokens(ids, v, "eval").unwrap_or_else(|e| panic!("{e}"));
        eng::reset(&self.s, &self.layers);
        put(&self.s.toks, 0, ids);
        let mut out = vec![];
        for i in 0..ids.len() - 1 {
            eng::gather(&self.ng, &self.s, ids, i);
            let cb = self.q.new_command_buffer();
            let e = cb.new_compute_command_encoder();
            self.enc_a(e, i);
            self.enc_b(e, i, false, true);
            e.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            if let Some(m) = &self.k.mega {
                m.check();
            }
            let lg = unsafe { std::slice::from_raw_parts(self.s.lg.contents() as *const f32, v) };
            let m = lg.iter().fold(f32::MIN, |a, &b| a.max(b)) as f64;
            let lse = m + lg.iter().map(|&x| ((x as f64) - m).exp()).sum::<f64>().ln();
            let (mut b1, mut b2, mut am) = (f32::MIN, f32::MIN, 0usize);
            for (j, &x) in lg.iter().enumerate() {
                if x > b1 {
                    b2 = b1;
                    b1 = x;
                    am = j
                } else if x > b2 {
                    b2 = x
                }
            }
            out.push([
                (lg[ids[i + 1] as usize] as f64 - lse) as f32,
                (b1 as f64 - lse) as f32,
                (b2 as f64 - lse) as f32,
                am as f32,
            ]);
        }
        out
    }

    /// teacher-forced main model like `eval`; `f(i, logits)` sees the full-vocab logits at every position i (predicting ids[i + 1])
    pub fn eval_logits(&self, ids: &[u32], mut f: impl FnMut(usize, &[f32])) {
        let v = crate::model_cfg::global_cfg().vocab;
        crate::ple::validate_tokens(ids, v, "eval_logits").unwrap_or_else(|e| panic!("{e}"));
        eng::reset(&self.s, &self.layers);
        put(&self.s.toks, 0, ids);
        for i in 0..ids.len() - 1 {
            eng::gather(&self.ng, &self.s, ids, i);
            let cb = self.q.new_command_buffer();
            let e = cb.new_compute_command_encoder();
            self.enc_a(e, i);
            self.enc_b(e, i, false, true);
            e.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            f(i, unsafe {
                std::slice::from_raw_parts(self.s.lg.contents() as *const f32, v)
            });
        }
    }

    /// MTP head check: teacher-forced main model at positions 0..n; after each position the MTP drafts t_{i+2} from
    /// (h_i, t_{i+1}). Dumps h_i, the MTP mixer output and the draft argmax (dense and lmh38) for big/ref/mtp_ref.py.
    pub fn mtp_check(&self, mt: &crate::mtp::Mtp, ids: &[u32]) {
        let mcfg = crate::model_cfg::global_cfg();
        let (d, h_dim, v) = (mcfg.d, mcfg.h(), mcfg.vocab);
        crate::mtp::validate_token_ids(ids, "mtp_check");
        eng::reset(&self.s, &self.layers);
        eng::reset(&self.s, std::slice::from_ref(&mt.layer));
        put(&self.s.toks, 0, ids);
        let n = ids.len() - 1;
        let db = self
            .dev
            .new_buffer(4 * n as u64 + 16, MTLResourceOptions::StorageModeShared);
        let dbm = self
            .dev
            .new_buffer(4 * n as u64 + 16, MTLResourceOptions::StorageModeShared);
        let (mut hs, mut mx, mut am, mut lm, mut main) = (vec![], vec![], vec![], vec![], vec![]);
        let mut mg: Vec<f32> = vec![]; // MTP draft logit margin top1 - top2 (confidence-gating study)
        for i in 0..n {
            eng::gather(&self.ng, &self.s, ids, i);
            let cb = self.q.new_command_buffer();
            let e = cb.new_compute_command_encoder();
            self.enc_a(e, i);
            self.enc_b(e, i, false, false);
            e.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            hs.extend(slice::<f32>(&self.s.h, h_dim));
            // main model greedy prediction at i (mixer reads s.h but leaves it intact): logits -> argmax
            let cb = self.q.new_command_buffer();
            let e = cb.new_compute_command_encoder();
            {
                let en = Enc::new(e, &self.k);
                en.mixer(&self.s, &self.hd);
                en.logits(&self.s, &self.hd);
                if let Some(l) = &self.lmh {
                    l.encode(en.encoder(), &self.s.mixed, 0, &dbm, 4 * i as u64);
                }
            }
            e.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            let lg = slice::<f32>(&self.s.lg, v);
            main.push(
                lg.iter()
                    .enumerate()
                    .fold(
                        (0u32, f32::MIN),
                        |b, (j, &x)| if x > b.1 { (j as u32, x) } else { b },
                    )
                    .0,
            );
            if self.lmh.is_some() {
                let pk_u32 = slice::<u32>(&dbm, i + 1)[i];
                crate::ple::validate_token(pk_u32, v, "mtp_check lmh")
                    .unwrap_or_else(|e| panic!("{e}"));
                let (pk, mx) = (pk_u32 as usize, *main.last().unwrap() as usize);
                if pk != mx {
                    let mut srt: Vec<f32> = lg.to_vec();
                    srt.sort_by(|a, b| b.partial_cmp(a).unwrap());
                    let rank = lg.iter().filter(|&&x| x > lg[pk]).count();
                    eprintln!("lm_head miss at {i}: dense argmax {mx} ({:.6}) vs pick {pk} ({:.6}, dense rank {rank}); top-2 gap {:.3e}", lg[mx], lg[pk], srt[0] - srt[1]);
                }
            }
            let cb = self.q.new_command_buffer();
            let e = cb.new_compute_command_encoder();
            let en = Enc::new(e, &self.k);
            mt.encode(&en, &self.s, &self.hd, i + 1, i);
            en.logits(&self.s, &self.hd);
            if let Some(l) = &self.lmh {
                l.encode(en.encoder(), &self.s.mixed, 0, &db, 4 * i as u64);
            }
            e.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            if let Some(m) = &self.k.mega {
                m.check();
            }
            mx.extend(slice::<f32>(&self.s.mixed, d));
            let lg = slice::<f32>(&self.s.lg, v);
            let (mut b1, mut b2, mut ai) = (f32::MIN, f32::MIN, 0u32);
            for (j, &x) in lg.iter().enumerate() {
                if x > b1 {
                    b2 = b1;
                    b1 = x;
                    ai = j as u32
                } else if x > b2 {
                    b2 = x
                }
            }
            am.push(ai);
            mg.push(b1 - b2);
        }
        if self.lmh.is_some() {
            lm = slice::<u32>(&db, n);
        }
        let w = |f: &str, b: Vec<u8>| std::fs::write(format!("{}/{f}", data_dir()), b).unwrap();
        w(
            "mtp_h.f32",
            hs.iter().flat_map(|x| x.to_le_bytes()).collect(),
        );
        w(
            "mtp_ids.u32",
            ids.iter().flat_map(|x| x.to_le_bytes()).collect(),
        );
        w(
            "mtp_q38c_mixed.f32",
            mx.iter().flat_map(|x| x.to_le_bytes()).collect(),
        );
        w(
            "mtp_q38c_arg.u32",
            am.iter().flat_map(|x| x.to_le_bytes()).collect(),
        );
        w(
            "mtp_main_arg.u32",
            main.iter().flat_map(|x| x.to_le_bytes()).collect(),
        );
        let tag = std::env::var("Q38_MTP_TAG").unwrap_or_default();
        w(
            &format!("mtp_margin{tag}.f32"),
            mg.iter().flat_map(|x| x.to_le_bytes()).collect(),
        );
        w(
            &format!("mtp_draft{tag}.u32"),
            am.iter().flat_map(|x| x.to_le_bytes()).collect(),
        );
        w(
            &format!("mtp_mainarg{tag}.u32"),
            main.iter().flat_map(|x| x.to_le_bytes()).collect(),
        );
        let agree = (0..n.saturating_sub(1))
            .filter(|&i| am[i] == ids[i + 2])
            .count();
        // speculative acceptance: the draft for t_{i+2} vs the main model's own greedy prediction at i+1
        let acc = (0..n.saturating_sub(1))
            .filter(|&i| am[i] == main[i + 1])
            .count();
        let mainacc = (0..n).filter(|&i| main[i] == ids[i + 1]).count();
        println!("mtp acceptance (draft == main greedy at i+1): {acc}/{} = {:.1}%; main greedy == actual next token: {mainacc}/{n}", n - 1, 100.0 * acc as f64 / (n - 1) as f64);
        println!("mtp: {n} positions; draft (dense argmax) == actual next-next token at {agree}/{} positions; lmh38 draft == dense draft at {}/{n}",
            n.saturating_sub(1), if lm.is_empty() { 0 } else { (0..n).filter(|&i| lm[i] == am[i]).count() });
        if self.lmh.is_some() {
            let lmm = slice::<u32>(&dbm, n);
            println!(
                "lm_head (Q38_LMH) main greedy == dense argmax at {}/{n}",
                (0..n).filter(|&i| lmm[i] == main[i]).count()
            );
        }
        println!("drafts: {:?}", &am[..n.min(24)]);
    }

    /// diagnostic: teacher-forced, one command buffer per layer; after each layer read the router logits and report the
    /// smallest gap between the 10th and 11th logit (a near-tie there makes the top-10 set flip under 1e-6 perturbations)
    pub fn margins(&self, ids: &[u32], lo: usize) -> Vec<(f32, usize)> {
        eng::reset(&self.s, &self.layers);
        put(&self.s.toks, 0, ids);
        let mut out = vec![];
        for i in 0..ids.len() - 1 {
            eng::gather(&self.ng, &self.s, ids, i);
            let cb = self.q.new_command_buffer();
            let e = cb.new_compute_command_encoder();
            Enc::new(e, &self.k).embed(&self.s, &self.hd, i);
            e.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            let mut best = (f32::MAX, 0usize);
            for (l, ly) in self.layers.iter().enumerate() {
                let cb = self.q.new_command_buffer();
                let e = cb.new_compute_command_encoder();
                Enc::new(e, &self.k).layer(&self.s, ly, i, i % nslot());
                e.end_encoding();
                cb.commit();
                cb.wait_until_completed();
                if i >= lo {
                    let topk = crate::model_cfg::global_cfg().topk;
                    let mut r: Vec<f32> = slice(&self.s.rs, crate::eng::ne());
                    r.sort_by(|a, b| b.partial_cmp(a).unwrap());
                    let g = r[topk - 1] - r[topk];
                    if g < best.0 {
                        best = (g, l);
                    }
                }
            }
            out.push(best);
        }
        out
    }
}
