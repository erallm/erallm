//! Drivers on top of eng.rs: per-module checks vs the MLX reference dumps, teacher-forced end-to-end eval, and `gen`.
use crate::eng::{self, nslot, Enc, Head, Kern, Layer, Loader, Scr, V};
use crate::lmh38;
use crate::st::Store;
use metal::*;
use std::time::Instant;

/// The one `Q38_MEGA` parser shared by the dispatch ([`mega_on`]) and every open-time guard: set to anything but
/// exactly `"0"` (including `""`, `"false"`, `"off"`) enables the megakernel; unset or non-UTF-8 disables it.
pub fn mega_flag(raw: Result<String, std::env::VarError>) -> bool {
    raw.is_ok_and(|v| v != "0")
}
/// Q38_MEGA (see [`mega_flag`]): GDN layers as one persistent dispatch each (mega.rs)
pub fn mega_on() -> bool {
    mega_flag(std::env::var(crate::wave2::ENV_MEGA))
}
/// Offline layer reference dump root (`ERALLM_TEST_ASSETS/layer_data`).
pub fn data_dir() -> String {
    crate::test_assets::layer_data()
}
fn slice<T: Copy>(b: &Buffer, n: usize) -> Vec<T> {
    unsafe { std::slice::from_raw_parts(b.contents() as *const T, n).to_vec() }
}
pub(crate) fn put<T: Copy>(b: &Buffer, off: usize, v: &[T]) {
    unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), (b.contents() as *mut T).add(off), v.len()) }
}

/// Exact dense affine-8 greedy head (`k_lm` + `k_argmax`) over the loaded `lm_q` / `lm_sb`, for any `(d, vocab)`.
fn lmh_dense(dev: &Device, hd: &Head, k: &Kern) -> crate::lmf1::Lm {
    let mcfg = crate::model_cfg::global_cfg();
    crate::lmf1::Lm::Dense(crate::lmf1::DenseLmHead::new(
        dev,
        k.pso("k_lm").clone(),
        k.pso("k_argmax").clone(),
        hd.lm_q.clone(),
        hd.lm_sb.clone(),
        mcfg.d,
        mcfg.vocab,
    ))
}

/// Greedy `lm_head` chosen at load ([`pick_lm_head`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LmPick {
    /// No head: dense logits + `k_argmax` inline (`Q38_LMH=dense`, or Wave 6B LM argmax without an STQ head).
    Inline,
    Stq,
    Frt1,
    L38,
    /// Exact dense affine-8 head ([`lmh_dense`]).
    Dense,
}

/// `Q38_LMH=dense` and an active Wave 6B LM argmax without an STQ head select no head; otherwise STQ-K6, FRT1
/// (`Q38_LMH=frt1`), or lmh38 when the geometry is `[V, D]`, and the exact dense affine-8 head for every other
/// geometry (Recipe B `[248320, 2048]`), so MTP drafting and MTP verify always have a greedy head.
pub(crate) fn pick_lm_head(
    d: usize,
    vocab: usize,
    has_stq_lm: bool,
    lm_argmax_on: bool,
    q38_lmh: Option<&str>,
) -> LmPick {
    if q38_lmh == Some("dense") {
        return LmPick::Inline;
    }
    if has_stq_lm {
        return LmPick::Stq;
    }
    if lm_argmax_on {
        return LmPick::Inline;
    }
    let pruned_ok = d == crate::lmf1::D && vocab == crate::lmf1::V;
    match (pruned_ok, q38_lmh == Some("frt1")) {
        (true, true) => LmPick::Frt1,
        (true, false) => LmPick::L38,
        (false, _) => LmPick::Dense,
    }
}

fn lmh_pruned_with(
    dev: &Device,
    hd: &Head,
    k: &Kern,
    dir: &std::path::Path,
    lm_argmax_mode: crate::backend::spec_runtime::Tri,
) -> Option<crate::lmf1::Lm> {
    let mcfg = crate::model_cfg::global_cfg();
    let q38_lmh = std::env::var("Q38_LMH").ok();
    let pick = pick_lm_head(
        mcfg.d,
        mcfg.vocab,
        hd.stq_lm.is_some(),
        lm_argmax_mode == crate::backend::spec_runtime::Tri::On,
        q38_lmh.as_deref(),
    );
    match pick {
        LmPick::Inline => return None,
        LmPick::Stq => {
            let (lb, sm) = hd.stq_lm.as_ref().expect("picked STQ");
            return Some(crate::lmf1::Lm::Stq(
                crate::lmf1::StqLmHead::new_with_lm_argmax_mode(
                    dev,
                    lb,
                    *sm,
                    k,
                    dir,
                    lm_argmax_mode,
                ),
            ));
        }
        LmPick::Frt1 => {
            return Some(crate::lmf1::Lm::F1(crate::lmf1::Frt1::new(
                dev, &hd.lm_q, &hd.lm_sb,
            )));
        }
        LmPick::Dense => {
            eprintln!(
                "lm_head: pruned heads need d={} vocab={}; using the exact dense affine-8 lm_head for d={} vocab={}",
                crate::lmf1::D,
                crate::lmf1::V,
                mcfg.d,
                mcfg.vocab
            );
            return Some(lmh_dense(dev, hd, k));
        }
        LmPick::L38 => {}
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

    /// Tri-state Wave 6C bind: `Auto` compile/TG failure clears `hc_pf` + cascades `Auto` `mps_pf`; `On` fails closed.
    pub(crate) fn try_bind_wave6c_tri(
        &mut self,
        tri: &mut crate::backend::prefill_auto::PrefillTri,
    ) -> erallm_runtime::Result<()> {
        let want = tri.hc_pf != crate::backend::spec_runtime::Tri::Off;
        let res = self.k.try_bind_wave6c(&self.dev, want);
        let on = crate::backend::prefill_auto::resolve_single_bind(
            &mut tri.hc_pf,
            Some(&mut tri.mps_pf),
            res,
        )?;
        self.s.w6c_hc_pf = on;
        Ok(())
    }

    /// Tri-state Wave 6E bind: `Auto` compile/TG failure clears `qsa_masked`; `On` fails closed.
    pub(crate) fn try_bind_wave6e_tri(
        &mut self,
        tri: &mut crate::backend::prefill_auto::PrefillTri,
    ) -> erallm_runtime::Result<()> {
        let want = tri.qsa_masked != crate::backend::spec_runtime::Tri::Off;
        let res = self.k.try_bind_wave6e(&self.dev, want);
        let on = crate::backend::prefill_auto::resolve_single_bind(&mut tri.qsa_masked, None, res)?;
        let mask_rows = self.s.prefill_rows.max(crate::prefill::prefill_m());
        self.s.w6e = eng::W6eScr::new(&self.dev, on, mask_rows);
        Ok(())
    }

    /// Tri-state Wave 6G bind: `Auto` compile/TG failure clears `gdn_wy`; `On` fails closed.
    pub(crate) fn try_bind_wave6g_gdn_tri(
        &mut self,
        tri: &mut crate::backend::prefill_auto::PrefillTri,
    ) -> erallm_runtime::Result<()> {
        let want = tri.gdn_wy != crate::backend::spec_runtime::Tri::Off;
        let res = self.k.try_bind_wave6g_gdn(&self.dev, want);
        let on = crate::backend::prefill_auto::resolve_single_bind(&mut tri.gdn_wy, None, res)?;
        self.s.w6g_gdn = eng::W6gGdnScr::new(&self.dev, on, self.s.prefill_rows);
        if on {
            if let Some(res) = self.residency.as_mut() {
                res.add_bufs(&self.s.w6g_gdn.bufs());
            }
        }
        Ok(())
    }

    /// Tri-state Wave 6C/6E/6G GPU bind: `Auto` compile/TG failures demote cleanly; `On` fails closed.
    pub(crate) fn try_bind_prefill_waves_tri(
        &mut self,
        tri: &mut crate::backend::prefill_auto::PrefillTri,
    ) -> erallm_runtime::Result<()> {
        self.try_bind_wave6c_tri(tri)?;
        self.try_bind_wave6e_tri(tri)?;
        self.try_bind_wave6g_gdn_tri(tri)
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
    let mode =
        crate::lmf1::lm_argmax_from_env(&|n| std::env::var(n)).unwrap_or_else(|e| panic!("{e}"));
    let resolved = match mode {
        crate::backend::spec_runtime::Tri::Off => crate::backend::spec_runtime::Tri::Off,
        crate::backend::spec_runtime::Tri::On => crate::backend::spec_runtime::Tri::On,
        crate::backend::spec_runtime::Tri::Auto => {
            let lmh_conflict = std::env::var("Q38_LMH")
                .ok()
                .is_some_and(|v| v == "dense" || v == "frt1");
            if lmh_conflict {
                crate::backend::spec_runtime::Tri::Off
            } else {
                let mcfg = crate::model_cfg::global_cfg();
                crate::backend::spec_runtime::resolve_wave6b_lm_head_metadata(
                    mode,
                    store,
                    mcfg.d,
                    mcfg.vocab,
                    |s, k| {
                        let info = s.t.get(k)?;
                        Some(crate::backend::open_guards::TensorShapeDesc {
                            dtype: &info.dtype,
                            shape: &info.shape,
                            byte_len: info.end.checked_sub(info.start)?,
                        })
                    },
                )
                .unwrap_or(crate::backend::spec_runtime::Tri::Off)
            }
        }
    };
    load_model_with_lm_argmax(
        store,
        w2,
        w3,
        w4,
        w6,
        resolved,
        crate::backend::spec_runtime::Tri::Off,
    )
}

pub fn load_model_with_lm_argmax(
    store: &Store,
    w2: crate::wave2::Wave2Cfg,
    w3: crate::qsa::wave3::Wave3QsaCfg,
    w4: crate::wave4::Wave4Cfg,
    w6: crate::wave2::Wave6aCfg,
    lm_argmax_mode: crate::backend::spec_runtime::Tri,
    w6h_decode: crate::backend::spec_runtime::Tri,
) -> Model {
    use crate::backend::spec_runtime::Tri;
    let mut tri = crate::backend::prefill_auto::PrefillTri {
        moe_half: if w2.moe_half { Tri::On } else { Tri::Off },
        pf_moe2048: if w6.pf_moe2048 { Tri::On } else { Tri::Off },
        moe_smat: if w6.w6d.moe_smat { Tri::On } else { Tri::Off },
        hc_pf: Tri::Off,
        mps_pf: Tri::Off,
        gdn_wy: Tri::Off,
        qsa_masked: Tri::Off,
    };
    load_model_with_prefill_tri(store, w2, w3, w4, w6, lm_argmax_mode, w6h_decode, &mut tri)
        .unwrap_or_else(|e| panic!("{e}"))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn load_model_with_prefill_tri(
    store: &Store,
    w2: crate::wave2::Wave2Cfg,
    mut w3: crate::qsa::wave3::Wave3QsaCfg,
    w4: crate::wave4::Wave4Cfg,
    mut w6: crate::wave2::Wave6aCfg,
    lm_argmax_mode: crate::backend::spec_runtime::Tri,
    w6h_decode: crate::backend::spec_runtime::Tri,
    tri: &mut crate::backend::prefill_auto::PrefillTri,
) -> erallm_runtime::Result<Model> {
    let dev = Device::system_default().unwrap();
    let q = dev.new_command_queue();
    let cfg = eng::read_cfg(store);
    let layer_is_linear = eng::resolve_layer_is_linear(store, &cfg)
        .unwrap_or_else(|e| panic!("invalid layer schedule: {e}"));
    let t0 = Instant::now();
    let nl = cfg["num_hidden_layers"].as_u64().unwrap() as usize;
    assert_eq!(
        layer_is_linear.len(),
        nl,
        "layer_is_linear length {} != num_hidden_layers {nl}",
        layer_is_linear.len()
    );
    let layer_is_linear: &[bool] = &layer_is_linear;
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
                    *slots[l].lock().unwrap() =
                        Some(eng::load_layer(&dev, &ld, l, layer_is_linear[l]));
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
    crate::qsa::wave3::bind_wave3_with_auto_fallback(&mut w3, w6h_decode, |cfg| {
        k.try_bind_wave3(&dev, cfg)
    })
    .unwrap_or_else(|e| panic!("{e}"));
    k.bind_wave4(&dev, &w4);
    if mega_on() {
        let t = Instant::now();
        k.mega = Some(crate::mega::Mega::new(&dev, &layers));
        eprintln!(
            "mega layer kernels built in {:.1}s",
            t.elapsed().as_secs_f64()
        );
    }
    let alloc_m = crate::prefill::prefill_alloc_rows(w2.tail_merge_max);
    let bmax_rows = eng::scr_bmax_rows(&w6, eng::mscr);
    let mo = crate::wave2::w6_moe_alloc_rows(crate::wave2::moe_rows_w6(alloc_m, &w6), bmax_rows);
    let (mut pf_moe, mut moe_smat) = (w6.pf_moe2048, w6.w6d.moe_smat);
    let (w6_pre, w6d_pre) = crate::backend::prefill_auto::resolve_w6a_6d_bind(
        tri,
        w6.dense_smem,
        w6.w6d.k6_smat,
        &mut pf_moe,
        &mut moe_smat,
        |pf, ds| {
            let c = crate::wave2::Wave6aCfg {
                pf_moe2048: pf,
                dense_smem: ds,
                ..w6
            };
            eng::W6Scr::try_new(&dev, &c, mo)
        },
        |k6, ms| {
            let d = crate::stq_kern::wave6d_cfg::Wave6dCfg {
                k6_smat: k6,
                moe_smat: ms,
            };
            eng::W6dScr::try_new(&dev, &d)
        },
    )?;
    w6.pf_moe2048 = pf_moe;
    w6.w6d.moe_smat = moe_smat;
    let _g_w6a = w6_pre.map(eng::PreboundW6aGuard::install);
    let _g_w6d = w6d_pre.map(eng::PreboundW6dGuard::install);
    let mut s = Scr::with_waves(&dev, w2, w3, w6);
    s.w4cfg = w4;
    if std::env::var("Q38_MEMREP").is_ok() {
        eng::memrep(&layers, &s);
    }
    k.bind_q4ples1(&dev, &ng.trellis);
    let lmh = lmh_pruned_with(&dev, &hd, &k, &store.dir, lm_argmax_mode);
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
    Ok(Model {
        residency,
        dev,
        q,
        k,
        s,
        hd,
        layers,
        ng,
        lmh,
    })
}

mod decode;
mod eval;
mod kprof;
mod pfprof;
#[cfg(test)]
mod stqchk_helpers;
#[cfg(test)]
mod stqchk_tests;

pub(crate) use pfprof::{pfprof_category, pfprof_chunk_kind, pfprof_chunk_kind_with_topk};
#[cfg(test)]
use stqchk_helpers::{
    checked_cosine, checked_max, checked_rel_err, default_stqchk_baseline_dir,
    default_stqchk_hidden_dir, load_stq_baseline_prompts, read_bf16_boundary_row,
    require_stqchk_full_fixtures, validate_stqchk_cos_thr, verify_mtp_full_greedy_coverage,
};
