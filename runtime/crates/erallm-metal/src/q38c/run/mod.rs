//! Drivers on top of eng.rs: per-module checks vs the MLX reference dumps, teacher-forced end-to-end eval, and `gen`.
use crate::eng::{self, nslot, Enc, Head, Kern, Layer, Loader, Scr, V};
use crate::lmh38;
use crate::st::Store;
use metal::*;
use std::time::Instant;

/// Q38_MEGA=1: GDN layers as one persistent dispatch each (mega.rs)
pub fn mega_on() -> bool {
    std::env::var("Q38_MEGA").map(|v| v != "0").unwrap_or(false)
}
/// Offline layer reference dump root (`ERALLM_TEST_ASSETS/layer_data`).
pub fn data_dir() -> String {
    crate::test_assets::layer_data()
}
fn read_f32(p: &str) -> Vec<f32> {
    std::fs::read(p)
        .unwrap_or_else(|e| panic!("{p}: {e}"))
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}
fn slice<T: Copy>(b: &Buffer, n: usize) -> Vec<T> {
    unsafe { std::slice::from_raw_parts(b.contents() as *const T, n).to_vec() }
}
/// Q38_MTP_DYN=1: Dinkelbach next-step M for the M > 3 MTP + PLD decode (gen_mtp_x)
pub fn mtpdyn_on() -> bool {
    std::env::var("Q38_MTP_DYN")
        .map(|v| v == "1")
        .unwrap_or(false)
}
pub(crate) fn put<T: Copy>(b: &Buffer, off: usize, v: &[T]) {
    unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), (b.contents() as *mut T).add(off), v.len()) }
}
fn maxerr(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max)
}

/// Temperature sampling over full-vocab logits (deterministic xorshift64* PRNG, safe against NaN/Inf).
pub(crate) fn sample_logits_temp(logits: &[f32], temp: f32, rng: &mut u64) -> u32 {
    if logits.is_empty() {
        return 0;
    }
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v.is_finite() && v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    if temp <= 0.0 || !temp.is_finite() || !best_v.is_finite() {
        return best_i as u32;
    }
    let inv_t = 1.0f64 / (temp as f64);
    let max_f = best_v as f64;
    let mut sum = 0.0f64;
    for &v in logits {
        if v.is_finite() {
            sum += ((v as f64 - max_f) * inv_t).exp();
        }
    }
    if !sum.is_finite() || sum <= 0.0 {
        return best_i as u32;
    }
    let mut x = *rng;
    if x == 0 {
        x = 0x2545_F491_4F6C_DD1D;
    }
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *rng = x;
    let u = ((x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    let mut target = u * sum;
    for (i, &v) in logits.iter().enumerate() {
        if v.is_finite() {
            let p = ((v as f64 - max_f) * inv_t).exp();
            if target <= p {
                return i as u32;
            }
            target -= p;
        }
    }
    best_i as u32
}

fn lmh_pruned(dev: &Device, hd: &Head, k: &Kern, dir: &std::path::Path) -> Option<crate::lmf1::Lm> {
    let on =
        crate::lmf1::lm_argmax_from_env(&|n| std::env::var(n)).unwrap_or_else(|e| panic!("{e}"));
    lmh_pruned_with(dev, hd, k, dir, on)
}

fn lmh_pruned_with(
    dev: &Device,
    hd: &Head,
    k: &Kern,
    dir: &std::path::Path,
    lm_argmax_on: bool,
) -> Option<crate::lmf1::Lm> {
    let mcfg = crate::model_cfg::global_cfg();
    if std::env::var("Q38_LMH")
        .map(|v| v == "dense")
        .unwrap_or(false)
    {
        return None;
    }
    if let Some((lb, sm)) = &hd.stq_lm {
        return Some(crate::lmf1::Lm::Stq(
            crate::lmf1::StqLmHead::new_with_lm_argmax(dev, lb, *sm, k, dir, lm_argmax_on),
        ));
    }
    if lm_argmax_on {
        return None;
    }
    if std::env::var("Q38_LMH")
        .map(|v| v == "frt1")
        .unwrap_or(false)
    {
        if !crate::lmf1::Frt1::supports_cfg(mcfg) {
            eprintln!(
                "lmh frt1: unsupported for d={} vocab={} (affine FRT1 requires d={} vocab={}); falling back to dense lm_head",
                mcfg.d, mcfg.vocab, crate::lmf1::D, crate::lmf1::V
            );
            return None;
        }
        return Some(crate::lmf1::Lm::F1(crate::lmf1::Frt1::new(
            dev, &hd.lm_q, &hd.lm_sb,
        )));
    }
    if mcfg.d != crate::lmf1::D || mcfg.vocab != crate::lmf1::V {
        eprintln!(
            "lmh38: unsupported for d={} vocab={} (requires d={} vocab={}); falling back to dense lm_head",
            mcfg.d, mcfg.vocab, crate::lmf1::D, crate::lmf1::V
        );
        return None;
    }
    let t0 = Instant::now();
    let calib = std::fs::read(format!("{}/lmh38_calib.bin", data_dir())).expect("lmh38 calib");
    let qs =
        unsafe { std::slice::from_raw_parts(hd.lm_q.contents() as *const u8, mcfg.vocab * mcfg.d) };
    let sb = unsafe {
        std::slice::from_raw_parts(
            hd.lm_sb.contents() as *const u32,
            mcfg.vocab * mcfg.lm_ng64(),
        )
    };
    let h = lmh38::Lmh38::new(
        dev,
        &lmh38::Weights { qs, sb },
        &calib,
        Some((hd.lm_q.clone(), hd.lm_sb.clone())),
    );
    eprintln!(
        "lmh38 exact pruned lm_head built in {:.1}s",
        t0.elapsed().as_secs_f64()
    );
    Some(crate::lmf1::Lm::L38(h))
}

pub struct Model {
    /// ADR-0003 Rank 2 macOS 15+ `MTLResidencySet` (`ERALLM_METAL_RESIDENCY_SET`); first field so
    /// it detaches from `q` and ends residency before any member buffer is released.
    pub residency: Option<crate::backend::residency::ResidencySet>,
    pub dev: Device,
    pub q: CommandQueue,
    pub k: Kern,
    pub s: Scr,
    pub hd: Head,
    pub layers: Vec<Layer>,
    pub ng: crate::ple::Ngram,
    pub lmh: Option<crate::lmf1::Lm>,
}

impl Model {
    /// ADR-0003 Wave 6C: bind the `ERALLM_METAL_WAVE6_HC_PF` value validated once at open (compiles
    /// `wave6_hc.metal` only when `hc_pf`); `Scr` keeps the copy dispatch reads (no env re-read after open).
    pub fn with_wave6c(mut self, hc_pf: bool) -> Model {
        self.k.bind_wave6c(&self.dev, hc_pf);
        self.s.w6c_hc_pf = hc_pf;
        self
    }

    /// ADR-0003 Wave 6E-1: bind the open-validated `ERALLM_METAL_WAVE6_QSA_MASKED` (compiles `wave6e_qsa.metal` and
    /// allocates its chunk-local scratch sized to `prefill_rows` only when `on`); dispatch reads only `Scr::w6e`.
    pub fn with_wave6e(mut self, on: bool) -> Model {
        self.k.bind_wave6e(&self.dev, on);
        let mask_rows = self.s.prefill_rows.max(crate::prefill::prefill_m());
        self.s.w6e = eng::W6eScr::new(&self.dev, on, mask_rows);
        self
    }

    /// ADR-0003 Wave 6G-1: bind the open-validated `ERALLM_METAL_WAVE6_GDN_WY` (compiles `wave6g_gdn_wy.metal`,
    /// allocates WY scratch, and adds it to `residency` only when `on`); dispatch reads only `Scr::w6g_gdn`.
    pub fn with_wave6g_gdn(mut self, on: bool) -> Model {
        self.k.bind_wave6g_gdn(&self.dev, on);
        self.s.w6g_gdn = eng::W6gGdnScr::new(&self.dev, on, self.s.prefill_rows);
        if on {
            if let Some(res) = self.residency.as_mut() {
                res.add_bufs(&self.s.w6g_gdn.bufs());
            }
        }
        self
    }
}

/// Load with every Wave 2 / Wave 3 / Wave 4 / Wave 6A toggle off (diagnostic / check paths). Wave 6A is passed as
/// `WAVE6A_OFF` explicitly, so valid Wave 6A process env alongside `WAVE2_OFF` never panics here; Wave 6C is
/// explicitly off.
pub fn load_model(store: &Store) -> Model {
    let (w2, w6) = crate::wave2::DIAG_WAVES;
    load_model_with(
        store,
        w2,
        crate::qsa::wave3::WAVE3_OFF,
        crate::wave4::WAVE4_OFF,
        w6,
    )
    .with_wave6c(false)
}

/// `w2` / `w3` / `w4` / `w6`: the validated Wave 2 / Wave 3 / Wave 4 / Wave 6A toggles of this session (stored on
/// `Model::s`, never cached process-wide or reread from env); `w3` / `w4` also select kernels bound on `Model::k`.
pub fn load_model_with(
    store: &Store,
    w2: crate::wave2::Wave2Cfg,
    w3: crate::qsa::wave3::Wave3QsaCfg,
    w4: crate::wave4::Wave4Cfg,
    w6: crate::wave2::Wave6aCfg,
) -> Model {
    let on =
        crate::lmf1::lm_argmax_from_env(&|n| std::env::var(n)).unwrap_or_else(|e| panic!("{e}"));
    load_model_with_lm_argmax(store, w2, w3, w4, w6, on)
}

pub fn load_model_with_lm_argmax(
    store: &Store,
    w2: crate::wave2::Wave2Cfg,
    w3: crate::qsa::wave3::Wave3QsaCfg,
    w4: crate::wave4::Wave4Cfg,
    w6: crate::wave2::Wave6aCfg,
    lm_argmax_on: bool,
) -> Model {
    let dev = Device::system_default().unwrap();
    let q = dev.new_command_queue();
    let cfg = eng::read_cfg(store);
    let t0 = Instant::now();
    let nl = cfg["num_hidden_layers"].as_u64().unwrap() as usize;
    let nthreads: usize = std::env::var("Q38_LOAD_THREADS")
        .map(|v| v.parse().unwrap())
        .unwrap_or(6);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let slots: Vec<std::sync::Mutex<Option<Layer>>> =
        (0..nl).map(|_| std::sync::Mutex::new(None)).collect();
    std::thread::scope(|sc| {
        for _ in 0..nthreads {
            sc.spawn(|| {
                let ld = Loader::new(store);
                loop {
                    let l = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if l >= nl {
                        break;
                    }
                    *slots[l].lock().unwrap() = Some(eng::load_layer(&dev, &ld, l, &cfg));
                }
            });
        }
    });
    let layers: Vec<Layer> = slots
        .into_iter()
        .map(|m| m.into_inner().unwrap().unwrap())
        .collect();
    eng::sep_convert(&dev, &q, &layers.iter().collect::<Vec<_>>());
    let ld = Loader::new(store);
    let hd = eng::load_head(&dev, &ld);
    let gb = layers.iter().map(|l| l.a.length() as f64).sum::<f64>() / 1e9
        + (hd.a.length()
            + hd.lm_q.length()
            + hd.lm_sb.length()
            + hd.stq_lm.as_ref().map(|(b, _)| b.length()).unwrap_or(0)) as f64
            / 1e9;
    eprintln!("packed {nl} layers + head: {gb:.2} GB of Metal buffers in {:.1}s ({} threads, F_NOCACHE reads); A8 MMA {}, STQ {}, PLE {}", t0.elapsed().as_secs_f64(), nthreads,
        match (eng::a8_mma_on(), std::env::var_os("Q38_A8_MMA").is_some()) { (true, true) => "on (Q38_A8_MMA)", (true, false) => "on (MTP process default)", (false, true) => "off (Q38_A8_MMA)", (false, false) => "off (default)" },
        if eng::stq_on() { "on (trellis-w15)" } else { "off" },
        if eng::q4ples1() { "q4ples1" } else if eng::ple_bf16() { "bf16" } else { "4-bit" });
    eprintln!(
        "HC2 MMA {}",
        if eng::hc2mma_on() {
            if eng::hc2mma_v2() {
                "on (v2)"
            } else {
                "on"
            }
        } else {
            "off"
        }
    );
    // Declare `ng` before `k` so panic unwind drops `k` (releasing no-copy Q4PLES1 MTLBuffers)
    // before `ng` unmaps `ng.trellis.mmap`, matching `Model`'s field drop order.
    let ng = eng::ngram(store, &cfg);
    let mut k = Kern::new(&dev);
    k.bind_wave3(&dev, &w3);
    k.bind_wave4(&dev, &w4);
    if mega_on() {
        let t = Instant::now();
        k.mega = Some(crate::mega::Mega::new(&dev, &layers));
        eprintln!(
            "mega layer kernels built in {:.1}s",
            t.elapsed().as_secs_f64()
        );
    }
    let mut s = Scr::with_waves(&dev, w2, w3, w6);
    s.w4cfg = w4;
    if std::env::var("Q38_MEMREP").is_ok() {
        eng::memrep(&layers, &s);
    }
    k.bind_q4ples1(&dev, &ng.trellis);
    let lmh = lmh_pruned_with(&dev, &hd, &k, &store.dir, lm_argmax_on);
    let residency = crate::backend::residency::ResidencySet::attach(
        &dev,
        &q,
        &eng::resident_bufs(&layers, &hd, &s),
    );
    eprintln!(
        "MTLResidencySet {}; weight arenas {}",
        residency.as_ref().map_or("off".to_string(), |r| format!(
            "on ({} allocations)",
            r.members()
        )),
        if crate::backend::rank2::untracked_weights_on() {
            "untracked"
        } else {
            "hazard-tracked"
        }
    );
    Model {
        residency,
        dev,
        q,
        k,
        s,
        hd,
        layers,
        ng,
        lmh,
    }
}

/// MTP verify width of a serve request: an explicit Q38_MTP_M is used as given (the caller falls back to M = 1 when it
/// does not fit); otherwise the default, degraded to M = 2 when the default (> 2) does not fit.
fn mtp_width(explicit: Option<usize>, default: usize, fits: &dyn Fn(usize) -> bool) -> usize {
    match explicit {
        Some(v) => v,
        None => {
            if default > 2 && !fits(default) {
                2
            } else {
                default
            }
        }
    }
}

pub fn val_ids() -> Vec<(usize, Vec<u32>)> {
    let v: serde_json::Value = serde_json::from_slice(
        &std::fs::read(crate::test_assets::path("prefill_gold/val_ids.json")).unwrap(),
    )
    .unwrap();
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| {
            (
                x["P"].as_u64().unwrap() as usize,
                x["ids"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|t| t.as_u64().unwrap() as u32)
                    .collect(),
            )
        })
        .collect()
}

mod bmtp;
mod checks;
mod decode;
mod eval;
mod kprof;
mod mtp;
mod pfprof;
mod stqchk;
mod stqchk_helpers;
#[cfg(test)]
mod stqchk_tests;

pub use checks::{embchk, frtcheck, head, layer, m2check, mtpsmoke};
pub(crate) use pfprof::{pfprof_category, pfprof_chunk_kind, pfprof_chunk_kind_with_topk};
pub use stqchk::stqchk;
#[cfg(test)]
use stqchk_helpers::require_stqchk_full_fixtures;
pub(crate) use stqchk_helpers::{checked_cosine, checked_max, checked_rel_err};
use stqchk_helpers::{
    default_stqchk_baseline_dir, default_stqchk_hidden_dir, load_stq_baseline_prompts,
    parse_csv_u32, read_bf16_boundary_row, require_stqchk_full_fixtures_nl, stqchk_cos_check,
    stqchk_diag, validate_stqchk_cos_thr, verify_mtp_full_greedy_coverage, StqBaselinePrompt,
    STQCHK_DIAG_FAIL, STQCHK_MIN_COS_FLOOR,
};
