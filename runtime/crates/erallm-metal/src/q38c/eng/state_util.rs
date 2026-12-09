use super::*;

/// read the PLE constants (i64 tensors) of layer 1 and open the n-gram table
pub fn ngram(st: &Store, cfg: &serde_json::Value) -> ple::Ngram {
    let mcfg = crate::model_cfg::global_cfg();
    let l = cfg["ple_layer_ids"][0].as_u64().unwrap() as usize - 1;
    let rd = |n: &str| -> Vec<i64> {
        st.bytes(&format!("{PFX}{l}.ple.ple_embedding.{n}"))
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect()
    };
    let (m, s, o) = (
        rd("layer_multipliers"),
        rd("ngram_heads_vocab_sizes"),
        rd("ngram_heads_offsets"),
    );
    assert_eq!(cfg["ngram_size"].as_u64(), Some(3));
    assert_eq!(cfg["heads_per_ngram"].as_u64(), Some(8));
    let eos = cfg["ple_eos_token_id"].as_u64().unwrap() as u32;
    assert!(
        (eos as usize) < mcfg.vocab,
        "PLE ple_eos_token_id {eos} >= vocab {}",
        mcfg.vocab
    );
    let table = st
        .ckpt
        .as_deref()
        .and_then(|c| c.ple_path())
        .unwrap_or_else(|| panic!("PLE {}: no validated Q4PLES1 table", st.dir.display()));
    let ng = ple::Ngram::open_table(
        table,
        m.try_into().unwrap(),
        s.try_into().unwrap(),
        o.try_into().unwrap(),
        eos,
        mcfg.ple_head_dim,
        mcfg.vocab,
    );
    set_q4ples1(true);
    set_ple_bf16(false);
    set_ple_weight_scale(ng.weight_scale());
    ng
}

/// host side of one PLE step: hash the n-grams of position i (toks history) and gather into staging slot i % nslot()
pub fn gather(ng: &ple::Ngram, s: &Scr, hist: &[u32], i: usize) -> [i64; 16] {
    let rows = ng.rows(
        hist[i],
        if i >= 1 { Some(hist[i - 1]) } else { None },
        if i >= 2 { Some(hist[i - 2]) } else { None },
    );
    let sb = ng.slot_bytes();
    let dst = unsafe {
        std::slice::from_raw_parts_mut((s.stage.contents() as *mut u8).add((i % nslot()) * sb), sb)
    };
    ng.gather(&rows, dst);
    rows
}

/// the n-gram gathers of positions `i0 .. i0 + m` (one MTP verify step): read-ahead of all m x 16 rows first, then the copies
pub fn gather_m(ng: &ple::Ngram, s: &Scr, hist: &[u32], i0: usize, m: usize) {
    gather_m_into(ng, &s.stage, hist, i0, m)
}
/// gather_m into a given staging buffer (bmtp: request r's own)
pub fn gather_m_into(ng: &ple::Ngram, stage: &Buffer, hist: &[u32], i0: usize, m: usize) {
    let rows: Vec<[i64; 16]> = (i0..i0 + m)
        .map(|i| {
            ng.rows(
                hist[i],
                if i >= 1 { Some(hist[i - 1]) } else { None },
                if i >= 2 { Some(hist[i - 2]) } else { None },
            )
        })
        .collect();
    let base = stage.contents() as usize;
    let sb = ng.slot_bytes();
    ng.gather_n(&rows, &mut |j| unsafe {
        std::slice::from_raw_parts_mut((base as *mut u8).add(((i0 + j) % nslot()) * sb), sb)
    });
}

/// identity control blocks from step c0 on (keeps ctl[.][2], the RoPE delta): gen from a loaded state after an MTP run
pub(crate) fn ctl_identity_from(s: &Scr, c0: usize) {
    for c in c0..nslot() {
        s.set_ctl(c, c, true);
    }
}
/// zero a layer list's recurrent / KV / QSA indexer buffers (the MTP layer before a gen from a loaded state)
pub fn zero_layers(layers: &[Layer]) {
    let z = |b: &Buffer| unsafe {
        std::ptr::write_bytes(b.contents() as *mut u8, 0, b.length() as usize)
    };
    for l in layers {
        match &l.mix {
            Mix::Gdn {
                sc,
                sc2,
                sf,
                cs,
                fb,
                ..
            } => {
                z(sc);
                z(sc2);
                z(sf);
                for b in cs {
                    z(b);
                }
                for b in fb {
                    z(b);
                }
            }
            Mix::Attn {
                kc, vc, ik, ixr, ..
            } => {
                z(kc);
                z(vc);
                z(ik);
                z(ixr);
            }
        }
    }
}
/// snapshot / restore of the decode-mutated state of a loaded q38state (GDN S + conv windows, PLE ring): KV rows and QSA
/// pooled keys < L are never written by decode at positions >= L
pub fn snap_mut(s: &Scr, layers: &[Layer]) -> Vec<(Buffer, Vec<u8>)> {
    let cp = |b: &Buffer| {
        (b.clone(), unsafe {
            std::slice::from_raw_parts(b.contents() as *const u8, b.length() as usize).to_vec()
        })
    };
    let mut v = vec![cp(&s.ring)];
    for l in layers {
        if let Mix::Gdn {
            sc,
            sc2,
            sf,
            cs,
            fb,
            ..
        } = &l.mix
        {
            v.push(cp(sc));
            v.push(cp(sc2));
            v.push(cp(sf));
            for b in cs {
                v.push(cp(b));
            }
            for b in fb {
                v.push(cp(b));
            }
        }
    }
    v
}
pub fn restore_mut(v: &[(Buffer, Vec<u8>)]) {
    for (b, d) in v {
        unsafe { std::ptr::copy_nonoverlapping(d.as_ptr(), b.contents() as *mut u8, d.len()) }
    }
}
/// Q38_KV16 (default on; =0: f32): bf16 K / V caches (pfc / MLX native KV dtype; half the cache bytes and attention reads)
pub fn kv16() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("Q38_KV16").map(|v| v != "0").unwrap_or(true))
}
/// Q38_RSHTK (default on, needs Q38_A8_MMA): k_topk fused into the n1568 k_mma8 epilogue (R50 B1)
pub fn rshtk_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("Q38_RSHTK").map(|v| v != "0").unwrap_or(true))
}
/// Q38_IXPAR (default on): k_ix_proj without a barrier after k_ain (R50 B2 as a 0-ULP overlap; the row concat is not 0-ULP)
pub fn ixpar_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("Q38_IXPAR").map(|v| v != "0").unwrap_or(true))
}
/// Q38_SDNPAR (default on): no barrier between the SEP edn and the shared-down dispatch (R50 B4, disjoint buffers)
pub fn sdnpar_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("Q38_SDNPAR")
            .map(|v| v != "0")
            .unwrap_or(true)
    })
}
/// Q38_KV_Q = bf16 (default: the Q38_KV16 caches) | int8 | int4 (R69, opt-in): per-64 affine K / V codes with fp16
/// scale / bias (attn.rs kv_defs), every attention layer incl. the MTP layer; returns 0 | 8 | 4
pub fn kv_q() -> u32 {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("Q38_KV_Q").as_deref() {
        Err(_) | Ok("bf16") | Ok("") => 0,
        Ok("int8") => 8,
        Ok("int4") => 4,
        Ok(v) => panic!("Q38_KV_Q={v}: bf16 | int8 | int4"),
    })
}
/// bytes of one cache row (one kv head, one position, qsa_hd elements)
pub fn kv_row_bytes() -> usize {
    let hd = crate::model_cfg::global_cfg().qsa_hd;
    match kv_q() {
        8 => hd + hd / 16,
        4 => hd / 2 + hd / 16,
        _ => hd * if kv16() { 2 } else { 4 },
    }
}
/// bytes of one K (or V) cache: [qsa_kvh kv heads][TMAX][row]
pub fn kv_bytes() -> usize {
    crate::model_cfg::global_cfg().qsa_kvh * tmax() * kv_row_bytes()
}
/// Q38_KV_MTP = bf16 (default under Q38_KV_Q = int8 | int4) | q (R70): the MTP head layer's (index nl) own K / V cache dtype.
/// bf16 keeps the drafts at bf16 KV quality (R69: an int4 MTP cache cost -14 .. -20% tok/step) through the `_kb` copies of
/// the single-stream attention kernels (attn::attn_kb_msl); bgen / bmtp need Q38_KV_MTP=q
pub fn kvb_mtp() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        kv_q() != 0
            && match std::env::var("Q38_KV_MTP").as_deref() {
                Err(_) | Ok("bf16") | Ok("") => true,
                Ok("q") => false,
                Ok(v) => panic!("Q38_KV_MTP={v}: bf16 | q"),
            }
    })
}
/// bytes of one K (or V) cache of layer l (the MTP head's bf16 cache under kvb_mtp)
pub fn kv_bytes_layer(l: usize) -> usize {
    let cfg = crate::model_cfg::global_cfg();
    if l == cfg.nl && kvb_mtp() {
        cfg.qsa_kvh * tmax() * cfg.qsa_hd * if kv16() { 2 } else { 4 }
    } else {
        kv_bytes()
    }
}
/// attention kernel name for layer l (the MTP head's `_kb` copy under kvb_mtp)
pub fn akn(l: usize, n: &str) -> String {
    if l == crate::model_cfg::global_cfg().nl && kvb_mtp() {
        format!("{n}_kb")
    } else {
        n.to_string()
    }
}
/// R70 Q38_DYN_CUMQ=<q> | Q38_DYN_VECQ=<q0,q1[,..]> (M > 3, Q38_MTP_DYN=1): k_mtpdyn keeps MTP draft depth k while
/// prod_{j <= k} p_j >= q_k (p = the drafts' max-softmax); None = the R56 Dinkelbach rule over [3, am]
pub fn dyn_cumq() -> Option<Vec<f32>> {
    static V: std::sync::OnceLock<Option<Vec<f32>>> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let c = std::env::var("Q38_DYN_CUMQ")
            .ok()
            .filter(|v| !v.is_empty())
            .map(|v| v.parse::<f32>().expect("Q38_DYN_CUMQ: float"));
        let v = std::env::var("Q38_DYN_VECQ")
            .ok()
            .filter(|v| !v.is_empty())
            .map(|v| {
                v.split(',')
                    .map(|x| x.trim().parse::<f32>().expect("Q38_DYN_VECQ: floats"))
                    .collect::<Vec<f32>>()
            });
        assert!(
            !(c.is_some() && v.is_some()),
            "Q38_DYN_CUMQ and Q38_DYN_VECQ are exclusive"
        );
        let q = v.or(c.map(|c| vec![c; 5]));
        if let Some(q) = &q {
            assert!(
                (2..=5).contains(&q.len()) && q.iter().all(|x| (0.0..=1.0).contains(x)),
                "Q38_DYN_VECQ: 2 .. 5 thresholds in [0, 1]"
            );
        }
        q
    })
    .clone()
}
/// R70 Q38_PHAT_DEDUP (default 1 since R71, the R70 dynqdc default; 0 = the R56 k_phat): draft max-softmax with each candidate
/// counted once (lmf1 k_phat_dd; the old sum counts a forced row twice when it also ranks in the TOPK, p <= 0.5 for it)
pub fn phat_dedup() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("Q38_PHAT_DEDUP")
            .map(|v| v != "0")
            .unwrap_or(true)
    })
}
/// R70 Q38_DYN_LOW=1 (M > 3, Q38_MTP_DYN=1, exclusive with CUMQ / VECQ): k_mtpdyn's Dinkelbach rule over w in [1, am]
/// instead of [3, am]; set Q38_DYN_C to the masked M = 6 step costs (q38c kprof, Q38_KPROF_M=6 Q38_KPROF_W=w Q38_MASK_LO=1)
pub fn dyn_low() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let v = std::env::var("Q38_DYN_LOW")
            .map(|v| v == "1")
            .unwrap_or(false);
        assert!(
            !(v && dyn_cumq().is_some()),
            "Q38_DYN_LOW excludes CUMQ / VECQ"
        );
        v
    })
}
/// R70 Q38_DYN_ALLOW_M1 (default 1 when CUMQ / VECQ is set): depth 0 below q_0 -> an M = 1 verify step (else M = 2)
pub fn dyn_allow_m1() -> bool {
    std::env::var("Q38_DYN_ALLOW_M1")
        .map(|v| v != "0")
        .unwrap_or(dyn_cumq().is_some())
}
/// R70: the lowest token index masked by k_mact on M > 3 steps: 3 (default) | 1 (Q38_MASK_LO=1, implied by CUMQ / VECQ /
/// ALLOW_M1=1), so w = 1 / 2 steps also skip tokens 1, 2's per-token dispatches (MoE experts, QSA top-k, lm_head, MTP fce)
pub fn mask_lo() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        match std::env::var("Q38_MASK_LO")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
        {
            Some(v) => {
                assert!(v == 1 || v == 3, "Q38_MASK_LO: 1 | 3");
                v
            }
            None => {
                if dyn_cumq().is_some()
                    || dyn_low()
                    || std::env::var("Q38_DYN_ALLOW_M1")
                        .map(|v| v != "0")
                        .unwrap_or(false)
                {
                    1
                } else {
                    3
                }
            }
        }
    })
}
pub fn f2bf(x: f32) -> u16 {
    let u = x.to_bits();
    ((u.wrapping_add(0x7fff + ((u >> 16) & 1))) >> 16) as u16
}
/// K / V cache elements [off, off + n) as f32 / written from f32 (rounded to bf16 under Q38_KV16)
pub fn kv_read(b: &Buffer, off: usize, n: usize) -> Vec<f32> {
    assert!(
        kv_q() == 0,
        "kv_read: Q38_KV_Q={} caches have no element view (state save / load needs bf16)",
        kv_q()
    );
    unsafe {
        if kv16() {
            std::slice::from_raw_parts((b.contents() as *const u16).add(off), n)
                .iter()
                .map(|&h| f32::from_bits((h as u32) << 16))
                .collect()
        } else {
            std::slice::from_raw_parts((b.contents() as *const f32).add(off), n).to_vec()
        }
    }
}
pub fn kv_write(b: &Buffer, off: usize, v: &[f32]) {
    assert!(
        kv_q() == 0,
        "kv_write: Q38_KV_Q={} caches have no element view (state save / load needs bf16)",
        kv_q()
    );
    unsafe {
        if kv16() {
            let p = (b.contents() as *mut u16).add(off);
            for (i, &x) in v.iter().enumerate() {
                *p.add(i) = f2bf(x);
            }
        } else {
            std::ptr::copy_nonoverlapping(v.as_ptr(), (b.contents() as *mut f32).add(off), v.len());
        }
    }
}
pub fn reset(s: &Scr, layers: &[Layer]) {
    let z = |b: &Buffer| unsafe {
        std::ptr::write_bytes(b.contents() as *mut u8, 0, b.length() as usize)
    };
    z(&s.ring);
    ctl_identity(s);
    for l in layers {
        match &l.mix {
            Mix::Gdn {
                sc,
                sc2,
                sf,
                cs,
                fb,
                ..
            } => {
                z(sc);
                z(sc2);
                z(sf);
                for b in cs {
                    z(b);
                }
                for b in fb {
                    z(b);
                }
            }
            Mix::Attn { kc, vc, .. } => {
                z(kc);
                z(vc);
            }
        }
    }
}

pub fn extract_text_config(c: &serde_json::Value) -> serde_json::Value {
    c.get("text_config").unwrap_or(c).clone()
}

pub fn read_cfg(st: &Store) -> serde_json::Value {
    // The store carries the configuration validated when it was opened (no by-path reopen).
    let ckpt = st
        .ckpt
        .as_deref()
        .unwrap_or_else(|| panic!("checkpoint {}: not a runtime checkpoint", st.dir.display()));
    let c = ckpt.document().clone();
    let mcfg = crate::model_cfg::ModelCfg::from_topology_json(&c)
        .unwrap_or_else(|e| panic!("architecture.topology: {e}"));
    crate::model_cfg::init_global_cfg(mcfg.clone());
    set_rope_cfg(mcfg.rope.clone());
    if is_stq_store(st) {
        // Manifest codec declarations are validated by `erallm_format::open_checkpoint`.
        crate::stq::assert_trellis_w15_digest();
        set_stq_on(true);
    }
    // Native v1 RAM-resident PLE: the `Q4PLES1` table declared by `aux_containers.ple`.
    if let Some(sp_path) = ckpt.ple_path() {
        let h = crate::ple::Q4Ples1Header::read_header(sp_path)
            .unwrap_or_else(|e| panic!("PLE Q4PLES1 header {}: {e}", sp_path.display()));
        crate::ple::validate_ple_head_dim(h.head_dim, mcfg.ple_head_dim, "Q4PLES1", sp_path)
            .unwrap_or_else(|e| panic!("{e}"));
        set_q4ples1(true);
        set_ple_bf16(false);
        set_ple_weight_scale(h.weight_scale);
    }
    let ne = mcfg.ne;
    let was = *NE.get_or_init(|| ne);
    assert_eq!(
        was, ne,
        "num_experts: engine constants already fixed at {was}"
    );
    extract_text_config(&c)
}

static NE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
/// routed experts per MoE layer (architecture.topology num_experts; fixed per process by read_cfg; 288 if no config was read)
pub fn ne() -> usize {
    *NE.get_or_init(|| 288)
}
/// fix NE without a checkpoint (standalone kernel checks; panics if already fixed to another value)
pub fn ne_init(n: usize) {
    let w = *NE.get_or_init(|| n);
    assert_eq!(w, n, "num_experts already fixed at {w}");
}
/// row stride of s.rs: [router NE | shared gate SH_I | shared up SH_I] per token
pub fn rsh() -> usize {
    ne() + 2 * crate::model_cfg::global_cfg().sh_inter
}

#[allow(dead_code)]
pub fn unused(_: &Packed, _: &QMat) {}
/// the FRT3 expert kernels are compiled when a route-A overlay (Q38_DENSE3) is configured
pub fn moe3_kernels() -> bool {
    std::env::var("Q38_DENSE3").is_ok() || crate::moe_frt::moe_mix().is_some()
}
