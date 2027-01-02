use super::*;

pub struct Head {
    pub a: Buffer,
    pub(crate) emb_w: u64,
    pub(crate) emb_s: u64,
    pub(crate) emb_b: u64,
    pub(super) mx: HcW,
    pub lm_q: Buffer,
    pub lm_sb: Buffer,
    pub stq_lm: Option<(Buffer, StqM)>,
}

pub fn load_head(dev: &Device, ld: &Loader) -> Head {
    let cfg = crate::model_cfg::global_cfg();
    let (d, v, ng64) = (cfg.d, cfg.vocab, cfg.d / 64);
    let e = "language_model.model.embed_tokens.";
    let x = "language_model.model.hyper_connection_mixer.";
    let names = [
        format!("{e}weight"),
        format!("{e}scales"),
        format!("{e}biases"),
    ];
    let cap: usize = names
        .iter()
        .map(|k| ld.bytes_of(k) + 256)
        .chain(
            ld.st
                .t
                .keys()
                .filter(|k| k.starts_with(x))
                .map(|k| ld.bytes_of(k) + 256),
        )
        .sum::<usize>()
        + 4096;
    let mut a = Arena::new(dev, cap);
    let (emb_w, emb_s, emb_b) = (
        ld.raw(&mut a, &names[0]),
        ld.raw(&mut a, &names[1]),
        ld.raw(&mut a, &names[2]),
    );
    let down = ld.mat_any_shaped(
        &mut a,
        &[format!("{x}input_mix_weight_down")],
        &[(cfg.hc_lr, cfg.h())],
        Some(1024),
    );
    let up = ld.mat_any_shaped(
        &mut a,
        &[format!("{x}input_mix_weight_up")],
        &[(cfg.h(), cfg.hc_lr)],
        None,
    );
    let norm = ld.raw(&mut a, &format!("{x}hc_norm.weight"));
    ld.assert_single_tensor_family("language_model.lm_head");
    if ld.has_stq("language_model.lm_head") {
        let base = "language_model.lm_head";
        let lcap = ld.bytes_of(&format!("{base}.trellis"))
            + ld.bytes_of(&format!("{base}.suh"))
            + ld.bytes_of(&format!("{base}.svh"))
            + 2048;
        let mut la = Arena::new(dev, lcap);
        let sm = ld.stq_mat(&mut la, base, (d, v));
        return Head {
            a: a.buf,
            emb_w,
            emb_s,
            emb_b,
            mx: HcW {
                down,
                up,
                norm,
                inj: 0,
                cm: false,
            },
            lm_q: zbuf(dev, 16),
            lm_sb: zbuf(dev, 16),
            stq_lm: Some((la.into_buf(), sm)),
        };
    }
    // lm_head: two dedicated buffers at offset 0 (shared with lmh38)
    let mut la = Arena::new(dev, v * d + 256);
    let (_, qd) = la.alloc(v * d);
    ld.read_into("language_model.lm_head.weight", qd);
    let (s, b) = (
        ld.read("language_model.lm_head.scales"),
        ld.read("language_model.lm_head.biases"),
    );
    let lm_sb = dev.new_buffer((v * ng64 * 4) as u64, MTLResourceOptions::StorageModeShared);
    let sd = unsafe { std::slice::from_raw_parts_mut(lm_sb.contents() as *mut u32, v * ng64) };
    for g in 0..v * ng64 {
        sd[g] = u16::from_le_bytes([s[2 * g], s[2 * g + 1]]) as u32
            | (u16::from_le_bytes([b[2 * g], b[2 * g + 1]]) as u32) << 16;
    }
    Head {
        a: a.buf,
        emb_w,
        emb_s,
        emb_b,
        mx: HcW {
            down,
            up,
            norm,
            inj: 0,
            cm: false,
        },
        lm_q: la.buf,
        lm_sb,
        stq_lm: None,
    }
}

/// scratch buffers (one decode stream)
pub struct Scr {
    pub h: Buffer,
    pub(super) n: Buffer,
    pub(super) part: Buffer,
    pub(super) m: Buffer,
    pub(super) up: Buffer,
    pub(super) blk: Buffer,
    pub mixed: Buffer,
    pub(super) inj: Buffer,
    pub(super) proj: Buffer,
    pub(super) y: Buffer,
    pub(super) xo: Buffer,
    pub(super) br: Buffer,
    pub rs: Buffer,
    pub eid: Buffer,
    pub(crate) ew: Buffer,
    pub(crate) gu: Buffer,
    pub(crate) act: Buffer,
    pub(super) sact: Buffer,
    pub(crate) pd: Buffer,
    pub(super) sd: Buffer,
    pub(super) sg: Buffer,
    pub(super) fp: Buffer,
    pub(super) ctr: Buffer,
    pub(super) emb: Buffer,
    pub(crate) ring: Buffer,
    pub toks: Buffer,
    pub stage: Buffer,
    pub lg: Buffer,
    pub ctl: Buffer,
    /// Q38_MOE_MMA4 plan: spans [160] x 16 B, pair_tok [160], pair_slot [160], n_active, egu / edn indirect args
    pub(super) mp4: [Buffer; 6],
    pub fd: Buffer,
    /// QSA: indexer projections [M][640], query heads [M][4][128], block scores [TMAX / 4], selected blocks [512]
    pub(super) ixo: Buffer,
    pub(super) iq: Buffer,
    pub(super) isc: Buffer,
    pub(super) isel: Buffer,
    /// Q38_QSA_SPLIT partials [24][S][HD + 2]
    pub(super) qsp: Buffer,
    /// trellis-w15 STQ scratch: H128 pre-rotated halfs [M][6144], branch output [M][2560], K6 split-K partials, ragged MoE plan & indirect args
    pub stq_xp: Buffer,
    pub stq_br: Buffer,
    pub stq_k6p: Buffer,
    pub stq_tasks: Buffer,
    pub stq_slots: Buffer,
    pub stq_ia_egu: Buffer,
    pub stq_ia_edn: Buffer,
    pub stq_ntasks: Buffer,
    /// ADR-0003 Wave 2 opt-in scratch (no buffers unless the matching toggle / chunk width needs them).
    pub w2: W2Scr,
    /// Validated Wave 2 toggles this session was opened with (dispatch + chunk planning read only this copy).
    pub w2cfg: crate::wave2::Wave2Cfg,
    /// Allocated prefill chunk rows (`prefill_m()` plus the opt-in tail merge).
    pub prefill_rows: usize,
    /// ADR-0003 Wave 3 opt-in QSA scratch (no buffers unless a Wave 3 toggle is set; `Scr::with_waves`).
    pub w3: W3QsaScr,
    /// Validated Wave 3 toggles this session was opened with (dispatch reads only this copy).
    pub w3cfg: crate::qsa::wave3::Wave3QsaCfg,
    /// Validated ADR-0003 Wave 4 toggles (K6 M = 4..6 GEMV, MTP max drafts); no buffers live here.
    pub w4cfg: crate::wave4::Wave4Cfg,
    /// ADR-0003 Wave 6A opt-in pipelines + MoE planner scratch (empty unless a Wave 6A toggle is set).
    pub w6: W6Scr,
    /// Validated Wave 6A toggles this session was opened with (dispatch reads only this copy).
    pub w6cfg: crate::wave2::Wave6aCfg,
    /// ADR-0003 Wave 6D toggles (`w6cfg.w6d`) + `wave6d_smat.metal` pipelines (empty unless a toggle is set).
    pub w6d: W6dScr,
    /// ADR-0003 Wave 6C `ERALLM_METAL_WAVE6_HC_PF` validated once at open (`Model::with_wave6c`; never env-read here).
    pub w6c_hc_pf: bool,
    /// ADR-0003 Wave 6E-1 `ERALLM_METAL_WAVE6_QSA_MASKED` + its scratch (`Model::with_wave6e`; off by default).
    pub w6e: W6eScr,
    /// ADR-0003 Wave 6G-1 `ERALLM_METAL_WAVE6_GDN_WY` + its scratch (`Model::with_wave6g_gdn`; off by default).
    pub w6g_gdn: W6gGdnScr,
    /// ADR-0003 Wave 6H `ERALLM_METAL_WAVE6_DECODE` pipelines (`wave6h_cfg::bind`; off by default).
    pub w6h: Option<W6hScr>,
    /// ADR-0003 Wave 6I-1 `ERALLM_METAL_WAVE6_MPS_PF` opt-in flag (`mps_pf::bind`; off by default).
    pub mps_pf_on: bool,
    /// ADR-0003 Wave 6I-1 `ERALLM_METAL_WAVE6_MPS_PF` scratch & MPS cache (`mps_pf::bind`; off by default).
    pub mps_pf: Option<crate::mps_pf::MpsPfScr>,
    pub probit_stats: Buffer,
    pub probit_stats_print: bool,
}
/// max tokens per step (MTP verify: anchor + drafts; M = 4 .. 6 = Extend-Only MTP + PLD, RADAR R51)
pub const MMAX: usize = 6;
/// Q38_EID_SAME=1 (timing probe only, wrong output): FRT3 experts of tokens 1..M read token 0's expert ids
/// (100% expert overlap = the upper bound of an M-token expert union)
pub static EID_SAME: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub(super) fn eid_off(t: u64) -> u64 {
    if EID_SAME.load(std::sync::atomic::Ordering::Relaxed) {
        0
    } else {
        (4 * crate::model_cfg::global_cfg().topk) as u64 * t
    }
}
pub(crate) struct BmaxSlot(std::sync::Mutex<Option<usize>>);
impl BmaxSlot {
    pub(crate) const fn new() -> Self {
        Self(std::sync::Mutex::new(None))
    }
    pub(crate) fn get(&self) -> Option<usize> {
        *self.0.lock().unwrap_or_else(|e| e.into_inner())
    }
    pub(crate) fn replace(&self, val: Option<usize>) -> Option<usize> {
        std::mem::replace(&mut *self.0.lock().unwrap_or_else(|e| e.into_inner()), val)
    }
}
static BMAX_OVERRIDE: BmaxSlot = BmaxSlot::new();

/// Pin (or clear) the open-validated raw `Q38_BMAX` value so `bmax()` / `mscr()` across `Kern::new`, `msl`, `Scr`,
/// `W2Scr`, `Mtp`, and `stq_head` never reread the process env after open validation.
pub fn set_bmax_override(val: Option<usize>) -> Option<usize> {
    BMAX_OVERRIDE.replace(val)
}

/// RAII pin for `load_model_under_lock`: installs `val`, restores `prev` on early error / unwind, and `disarm()`s
/// once `acquire_device_lease` transfers ownership to `ActiveMetalDeviceLease` (whose `Drop` clears it).
pub(crate) struct BmaxPinGuard<'a> {
    slot: &'a BmaxSlot,
    prev: Option<usize>,
    armed: bool,
}
impl BmaxPinGuard<'static> {
    pub(crate) fn pin(val: Option<usize>) -> Self {
        Self::pin_in(&BMAX_OVERRIDE, val)
    }
}
impl<'a> BmaxPinGuard<'a> {
    pub(crate) fn pin_in(slot: &'a BmaxSlot, val: Option<usize>) -> Self {
        Self {
            slot,
            prev: slot.replace(val),
            armed: true,
        }
    }
    pub(crate) fn disarm(mut self) {
        self.armed = false;
    }
}
impl Drop for BmaxPinGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.slot.replace(self.prev);
        }
    }
}

pub(crate) fn bmax_with(pinned: Option<usize>, live: impl FnOnce() -> usize) -> usize {
    pinned.unwrap_or_else(live)
}

/// q38c bgen (Q38_BMAX = B): B concurrent M = 1 requests per batched step (scratch / M-token kernels up to max(MMAX, B))
pub fn bmax() -> usize {
    bmax_with(BMAX_OVERRIDE.get(), || {
        std::env::var("Q38_BMAX")
            .map(|v| v.parse().unwrap())
            .unwrap_or(0)
    })
}
pub fn mscr() -> usize {
    MMAX.max(bmax())
}
/// Scratch row floor (`Q38_BMAX`, >= `MMAX`) for `Scr::with_wave2_w6`: reuses the open-validated
/// `w6cfg.bmax_rows()` (no env reread / `parse().unwrap()` panic under Wave 6), falling back to `live_mscr` only
/// when Wave 6 is off (`None`).
pub(crate) fn scr_bmax_rows(
    w6cfg: &crate::wave2::Wave6aCfg,
    live_mscr: impl FnOnce() -> usize,
) -> usize {
    w6cfg.bmax_rows().unwrap_or_else(live_mscr)
}
/// Checked element product `factors.iter().product()` in `usize` (never wraps in release).
pub(crate) fn checked_scr_elems(label: &str, factors: &[usize]) -> Result<usize, String> {
    factors
        .iter()
        .try_fold(1usize, |acc, &x| acc.checked_mul(x))
        .ok_or_else(|| format!("Scr: `{label}` element count overflows usize"))
}

/// Checked FP32 buffer byte count `4 * elems` in `usize` (never wraps in release).
pub(crate) fn checked_scr_f32_bytes(label: &str, elems: usize) -> Result<usize, String> {
    elems
        .checked_mul(4)
        .ok_or_else(|| format!("Scr: `{label}` byte size ({elems} f32) overflows usize"))
}

/// per-step control block (u32 x CTLW): [0] = position of the step's token 0, [1] = acc (1: the previous step ended in
/// its final state; 0: resume from its token-0 checkpoint = the draft was rejected). Step c uses ctl[c * CTLW ..].
pub const CTLW: usize = 8;
impl Scr {
    /// Scratch with every Wave 2 toggle off (diagnostic / check paths).
    pub fn new(dev: &Device) -> Scr {
        Self::with_wave2(dev, crate::wave2::WAVE2_OFF)
    }
    /// Scratch for a session opened with the validated Wave 2 toggles `w2cfg`.
    pub fn with_wave2(dev: &Device, w2cfg: crate::wave2::Wave2Cfg) -> Scr {
        Self::with_wave2_w6(dev, w2cfg, crate::wave2::WAVE6A_OFF)
    }
    /// Scratch for validated Wave 2 + Wave 6A toggles. With `w6cfg` off this is exactly `with_wave2`. With
    /// `pf_moe2048` the MoE-local scratch covers the whole chunk, `pd` / `gu` grow to hold the aliased sorted FP16
    /// MoE inputs (`W6MoePlan`), and the Wave 2 MoE input buffers are not allocated (the Wave 6A path replaces them).
    pub fn with_wave2_w6(
        dev: &Device,
        w2cfg: crate::wave2::Wave2Cfg,
        w6cfg: crate::wave2::Wave6aCfg,
    ) -> Scr {
        w6cfg
            .validate(&w2cfg)
            .unwrap_or_else(|e| panic!("ADR-0003 Wave 6A: {e}"));
        let cfg = crate::model_cfg::global_cfg();
        let (d, h, hc_lr, inter, sh_i, topk, vocab) = (
            cfg.d,
            cfg.h(),
            cfg.hc_lr,
            cfg.inter,
            cfg.sh_inter,
            cfg.topk,
            cfg.vocab,
        );
        let (mix_proj, mix_out, pd_slots) = (cfg.mix_proj_max(), cfg.mix_out_max(), cfg.pd_slots());
        let prod = |label: &str, f: &[usize]| {
            checked_scr_elems(label, f).unwrap_or_else(|e| panic!("{e}"))
        };
        let part_elems = prod("part_mix", &[cfg.mix_out_nsl_max(), d]).max(cfg.hc_part_elems());
        let nb = |label: &str, n: usize| {
            let bytes = checked_scr_f32_bytes(label, n).unwrap_or_else(|e| panic!("{e}"));
            zbuf(dev, bytes)
        };
        let nbp = |label: &str, f: &[usize]| nb(label, prod(label, f));
        let alloc_m = crate::prefill::prefill_alloc_rows(w2cfg.tail_merge_max);
        let bmax_rows = scr_bmax_rows(&w6cfg, mscr);
        let mm = bmax_rows.max(alloc_m);
        // Wave 6C/6D: reuse open-validated `Q38_BMAX` rows (`w6cfg.bmax_rows()`), no env reread.
        let mo =
            crate::wave2::w6_moe_alloc_rows(crate::wave2::moe_rows_w6(alloc_m, &w6cfg), bmax_rows);
        // Wave 6A: `act` stays at the Wave 2 rows (the whole-chunk SwiGLU output lives in `pd`).
        let mo_act = bmax_rows.max(crate::wave2::moe_rows(alloc_m));
        let w6plan = (w6cfg.pf_moe2048 && stq_on()).then(|| {
            // Validate 32-bit MSL index bounds before any allocation (open already rejected with `Config`).
            crate::wave2::w6_index_bounds(cfg, mo).unwrap_or_else(|e| panic!("ADR-0003 {e}"));
            crate::stq_kern::msl_prefill_wave6::W6MoePlan::new(cfg, mo)
        });
        let w6_min =
            |base: usize, f: fn(&crate::stq_kern::msl_prefill_wave6::W6MoePlan) -> usize| {
                w6plan.as_ref().map_or(base, |p| base.max(f(p)))
            };
        let qsa_rows = MMAX.max(if mm > 6 {
            crate::prefill::QSA_PF_SUB
        } else {
            0
        });
        let proj_elems = prod("proj", &[mm, mix_proj])
            .checked_add(32)
            .unwrap_or_else(|| panic!("Scr: `proj` + 32 overflows usize"));
        let gu_base = prod("gu", &[mo, topk, 2, inter]);
        let gu_elems = if stq_on() {
            gu_base.max(prod(
                "gu_sk",
                &[32, topk, 2, crate::stq_kern::STQ_EGU_GU_SK, inter],
            ))
        } else {
            gu_base
        };
        let s = Scr {
            h: nbp("h", &[mm, h]),
            n: nbp("n", &[mm, h]),
            part: nbp("part", &[mm, part_elems]),
            m: nbp("m", &[mm, hc_lr]),
            up: nbp("up", &[mm, h]),
            blk: nbp("blk", &[mm, cfg.hc_blk_elems()]),
            mixed: nbp("mixed", &[mm, d]),
            inj: nbp("inj", &[mm, cfg.hc]),
            proj: nb("proj", proj_elems),
            y: nbp("y", &[mm, mix_out]),
            xo: nbp("xo", &[mm, mix_out]),
            br: nb("br", d),
            rs: nbp("rs", &[mo, rsh()]),
            eid: nbp("eid", &[mo, topk]),
            ew: nbp("ew", &[mo, topk]),
            gu: nb("gu", w6_min(gu_elems, |p| p.gu_floats)),
            act: nbp("act", &[mo_act, topk, inter]),
            sact: nbp("sact", &[mo, sh_i]),
            pd: nb(
                "pd",
                w6_min(prod("pd", &[mo, pd_slots, d]), |p| p.pd_floats),
            ),
            sd: nb("sd", d),
            sg: nb("sg", 4),
            fp: nb(
                "fp",
                // Legacy expert partials: batched prefill requires STQ experts, so only verify / batch rows get here.
                prod("fp_mix", &[4, mix_proj])
                    .max(prod("fp_egu", &[bmax_rows, crate::moe_bpu::EGU_PART])),
            ),
            ctr: nb("ctr", 4),
            emb: nbp("emb", &[mm, cfg.ple_dim]),
            ring: nbp("ring", &[16, h]),
            toks: nb(
                "toks",
                nslot()
                    .checked_add(1)
                    .unwrap_or_else(|| panic!("Scr: `toks` overflows usize")),
            ),
            stage: zbuf(dev, prod("stage", &[nslot(), ple_slot_bytes()])),
            lg: nb("lg", vocab),
            ctl: nbp("ctl", &[nslot(), CTLW]),
            mp4: [
                zbuf(dev, 160 * 16),
                zbuf(dev, 160 * 4),
                zbuf(dev, 160 * 4),
                zbuf(dev, 16),
                zbuf(dev, 16),
                zbuf(dev, 16),
            ],
            fd: nb("fd", crate::moe_f3d::FD_U32),
            ixo: nbp("ixo", &[mm, cfg.idx_qk_out()]),
            iq: nbp("iq", &[mm, cfg.idx_q_dim()]),
            isc: nbp("isc", &[qsa_rows, tmax() / 4]),
            isel: nbp("isel", &[qsa_rows, crate::qsa::topk()]),
            qsp: nbp(
                "qsp",
                &[cfg.qsa_qh, crate::qsa::qsa_split().max(1), cfg.qsa_hd + 2],
            ),
            stq_xp: if stq_on() {
                // Capacity: rows x widest dense input (`d`, `mix_out_max`, shared `down` = `sh_inter`).
                let rows = crate::wave2::stq_xp_rows(mm, w2cfg.unpack_k6);
                zbuf(dev, crate::stq_kern::wave6d_cfg::stq_xp_bytes(cfg, rows))
            } else {
                zbuf(dev, 16)
            },
            stq_br: if stq_on() {
                nbp("stq_br", &[mm.max(32), d])
            } else {
                zbuf(dev, 16)
            },
            stq_k6p: if stq_on() {
                nb("stq_k6p", 256 * 1024)
            } else {
                zbuf(dev, 16)
            },
            stq_tasks: if stq_on() {
                zbuf(
                    dev,
                    crate::stq_kern::STQ_MOE_PF_MAX_TILES
                        .max(crate::stq_kern::STQ_MOE_PREFILL_MAX_TASKS)
                        * 16,
                )
            } else {
                zbuf(dev, 16)
            },
            stq_slots: if stq_on() {
                zbuf(dev, crate::stq_kern::STQ_PF_MAX_SLOTS_CAP * 4)
            } else {
                zbuf(dev, 16)
            },
            stq_ia_egu: zbuf(dev, 32),
            stq_ia_edn: zbuf(dev, 16),
            stq_ntasks: zbuf(dev, 16),
            // Wave 6A MoE replaces the Wave 2 MoE input buffers (`w2cfg.moe_half` itself stays as validated).
            w2: W2Scr::new_with_mscr(
                dev,
                alloc_m,
                bmax_rows,
                &crate::wave2::Wave2Cfg {
                    moe_half: w2cfg.moe_half && !w6cfg.pf_moe2048,
                    ..w2cfg
                },
            ),
            w2cfg,
            prefill_rows: alloc_m,
            w3: W3QsaScr::default(),
            w3cfg: crate::qsa::wave3::WAVE3_OFF,
            w4cfg: crate::wave4::WAVE4_OFF,
            w6: W6Scr::new(dev, &w6cfg, mo),
            w6d: W6dScr::new(dev, &w6cfg.w6d),
            w6cfg,
            w6c_hc_pf: false,
            w6e: W6eScr::default(),
            w6g_gdn: W6gGdnScr::default(),
            w6h: None,
            mps_pf_on: false,
            mps_pf: None,
            probit_stats: zbuf(dev, 32),
            probit_stats_print: false,
        };
        // Wave 6A load-time prerequisite (a load panic surfaces as an open `Err` via the loader's `catch_unwind`).
        assert!(
            !w6cfg.dense_smem || !stq_on() || s.w2.k6.is_some(),
            "{}=1: unpack-once K6 scratch (W2Scr::k6) was not allocated",
            crate::wave2::ENV_W6_DENSE_SMEM
        );
        ctl_identity(&s);
        s
    }
    /// set step c's control block
    pub fn set_ctl(&self, c: usize, pos: usize, acc: bool) {
        self.set_ctl_v(c, pos, acc as u32)
    }
    /// ctl[c][2] of every control block = the RoPE position offset of the attention layers (q38state decode_rope_delta:
    /// multimodal prefixes rotate text after an image at seq index + delta; KV rows / toks / PLE slots keep the seq index)
    pub fn set_rope_delta(&self, d: i32) {
        let p = self.ctl.contents() as *mut u32;
        for c in 0..nslot() {
            unsafe {
                *p.add(c * CTLW + 2) = d as u32;
            }
        }
    }
    /// resume state code: 0 = checkpoint after token 0, 1 = final, 2 = checkpoint after token 1 (M = 3)
    pub fn set_ctl_v(&self, c: usize, pos: usize, v: u32) {
        let p = self.ctl.contents() as *mut u32;
        unsafe {
            *p.add(c * CTLW) = pos as u32;
            *p.add(c * CTLW + 1) = v;
        }
    }
}
/// R74 Q38_MEMREP=1: bytes of the non-weight Metal buffers (r25 MTLHeap interval-coloring audit): the step-transient
/// activations of Scr (aliasable within a step) vs the session-lived state (KV / indexer / GDN states / PLE stage / ctl / toks)
pub fn memrep(layers: &[Layer], s: &Scr) {
    let l = |b: &Buffer| b.length() as usize;
    let tr = scr_transient_bufs(s).into_iter().map(l).sum::<usize>();
    let sess = scr_session_bufs(s).into_iter().map(l).sum::<usize>();
    let (mut gdn, mut kv, mut ix) = (0usize, 0usize, 0usize);
    for ly in layers {
        match &ly.mix {
            Mix::Gdn {
                sc,
                sc2,
                sf,
                cs,
                fb,
                ..
            } => {
                gdn += l(sc)
                    + l(sc2)
                    + l(sf)
                    + cs.iter().map(l).sum::<usize>()
                    + fb.iter().map(l).sum::<usize>()
            }
            Mix::Attn {
                kc, vc, ik, ixr, ..
            } => {
                kv += l(kc) + l(vc);
                ix += l(ik) + l(ixr);
            }
        }
    }
    let mb = |b: usize| b as f64 / 1e6;
    eprintln!("memrep: Scr step-transient {:.2} MB | session-lived: Scr ring/toks/PLE stage/ctl {:.2} MB, GDN states {:.2} MB, KV {:.2} MB, QSA indexer {:.2} MB | total {:.2} MB",
        mb(tr), mb(sess), mb(gdn), mb(kv), mb(ix), mb(tr + sess + gdn + kv + ix));
}
/// Session-lived `Scr` buffers (ring / toks / PLE stage / ctl).
pub(crate) fn scr_session_bufs(s: &Scr) -> Vec<&Buffer> {
    vec![&s.ring, &s.toks, &s.stage, &s.ctl, &s.probit_stats]
}
/// Per-layer decode state buffers (GDN recurrent / conv / factor, KV, QSA indexer).
pub(crate) fn layer_state_bufs(ly: &Layer) -> Vec<&Buffer> {
    match &ly.mix {
        Mix::Gdn {
            sc,
            sc2,
            sf,
            cs,
            fb,
            ..
        } => [sc, sc2, sf].into_iter().chain(cs).chain(fb).collect(),
        Mix::Attn {
            kc, vc, ik, ixr, ..
        } => vec![kc, vc, ik, ixr],
    }
}
/// ADR-0003 Rank 2 `MTLResidencySet` members: immutable weight arenas (layers + head) plus every
/// session / step scratch and per-layer state buffer (RAM-resident; mmap-backed PLE views excluded).
pub(crate) fn resident_bufs<'a>(layers: &'a [Layer], hd: &'a Head, s: &'a Scr) -> Vec<&'a Buffer> {
    let mut v: Vec<&Buffer> = vec![&hd.a, &hd.lm_q, &hd.lm_sb];
    v.extend(hd.stq_lm.as_ref().map(|(b, _)| b));
    for ly in layers {
        v.push(&ly.a);
        v.extend(layer_state_bufs(ly));
    }
    v.extend(scr_session_bufs(s));
    v.extend(scr_transient_bufs(s));
    v
}
/// Step-transient `Scr` activations (aliasable within a step).
pub(crate) fn scr_transient_bufs(s: &Scr) -> Vec<&Buffer> {
    let mut v = vec![
        &s.h,
        &s.n,
        &s.part,
        &s.m,
        &s.up,
        &s.blk,
        &s.mixed,
        &s.inj,
        &s.proj,
        &s.y,
        &s.xo,
        &s.br,
        &s.rs,
        &s.eid,
        &s.ew,
        &s.gu,
        &s.act,
        &s.sact,
        &s.pd,
        &s.sd,
        &s.sg,
        &s.fp,
        &s.ctr,
        &s.emb,
        &s.lg,
        &s.fd,
        &s.ixo,
        &s.iq,
        &s.isc,
        &s.isel,
        &s.qsp,
        &s.stq_xp,
        &s.stq_br,
        &s.stq_k6p,
        &s.stq_tasks,
        &s.stq_slots,
        &s.stq_ia_egu,
        &s.stq_ia_edn,
        &s.stq_ntasks,
    ];
    v.extend(s.mp4.iter());
    v.extend(s.w2.bufs());
    v.extend(s.w3.bufs());
    v.extend(s.w6.bufs());
    v.extend(s.w6e.qmask.iter().chain(s.w6e.skip.iter()));
    v.extend(s.w6g_gdn.bufs());
    if let Some(m) = &s.mps_pf {
        v.extend(m.bufs());
    }
    v
}
/// M = 1 decoding: step c = position c, always accepted
pub(crate) fn ctl_identity(s: &Scr) {
    for c in 0..nslot() {
        s.set_ctl(c, c, true);
    }
    s.set_rope_delta(0);
}

/// one step's shape: `m` tokens, control block `c` (also the GDN conv-window parity c % 2)
#[derive(Clone, Copy, Debug)]
pub struct St {
    pub m: usize,
    pub c: usize,
}

/// Canonical RAM-resident O(1) split-plane `Q4PLES1\0` GPU handles (`k_ple_spec1_unif`).
pub struct Q4Ples1Gpu {
    pub code_shards: [(Buffer, u64); ple::Q4PLES1_MAX_SHARDS],
    pub scales_buf: Buffer,
    pub scales_delta: u32,
    pub mult_mask: Buffer,
    pub scale_lo_step: Buffer,
    pub mu_fp8: Buffer,
    pub mu_scale: Buffer,
    pub code_bytes: u32,
    pub shard_rows: u32,
    pub num_shards: u32,
    pub flags: u32,
    pub total_rows: u32,
    pub weight_scale: f32,
}

impl Q4Ples1Gpu {
    fn wrap_mmap_view(dev: &Device, mmap: &memmap2::Mmap, v: ple::PleMmapView) -> Buffer {
        let opt = MTLResourceOptions::StorageModeShared;
        // R14-B1: Validate view bounds against live `mmap.len()` BEFORE any pointer arithmetic.
        let data_end = v
            .page_offset
            .checked_add(v.delta)
            .and_then(|x| x.checked_add(v.data_len))
            .expect("Q4PLES1 mmap view range overflow");
        assert!(
            v.page_offset <= mmap.len() && data_end <= mmap.len(),
            "Q4PLES1 mmap view [{}..{data_end}) exceeds mmap len {}",
            v.page_offset,
            mmap.len()
        );
        let mapped_end = mmap
            .len()
            .checked_add(ple::Q4PLES1_PAGE_ALIGN - 1)
            .map(|x| (x / ple::Q4PLES1_PAGE_ALIGN) * ple::Q4PLES1_PAGE_ALIGN)
            .expect("Q4PLES1 mapped_end overflow");
        let ptr = unsafe { mmap.as_ptr().add(v.page_offset) };
        let aligned_ptr = (ptr as usize) % ple::Q4PLES1_PAGE_ALIGN == 0;
        let aligned_len = v.page_len > 0 && v.page_len % ple::Q4PLES1_PAGE_ALIGN == 0;
        let page_end = v.page_offset.checked_add(v.page_len);
        if aligned_ptr && aligned_len && page_end.is_some_and(|pe| pe <= mapped_end) {
            dev.new_buffer_with_bytes_no_copy(ptr as *const _, v.page_len as u64, opt, None)
        } else {
            let slice = &mmap[v.page_offset..data_end];
            if slice.len() >= 16 {
                dev.new_buffer_with_data(slice.as_ptr() as *const _, slice.len() as u64, opt)
            } else {
                let mut padded = [0u8; 16];
                padded[..slice.len()].copy_from_slice(slice);
                dev.new_buffer_with_data(padded.as_ptr() as *const _, 16, opt)
            }
        }
    }

    /// Wrap RAM-resident `Q4Ples1Table` mmap split planes (`1..=4` page-aligned zero-copy `codes` shards
    /// bound with `delta = codes_offset % 16384`, plus 1 zero-copy `scales` buffer) and shared metadata.
    pub fn from_table(dev: &Device, tbl: &ple::Q4Ples1Table) -> Self {
        let opt = MTLResourceOptions::StorageModeShared;
        let views = tbl.code_shard_views();
        let mut sbufs: Vec<(Buffer, u64)> = Vec::with_capacity(views.len());
        for &v in &views {
            assert_eq!(
                v.delta % 64,
                0,
                "Q4PLES1 codes shard delta {} not 64B-aligned",
                v.delta
            );
            sbufs.push((Self::wrap_mmap_view(dev, &tbl.mmap, v), v.delta as u64));
        }
        let s0 = sbufs[0].clone();
        let code_shards =
            std::array::from_fn(|i| sbufs.get(i).cloned().unwrap_or_else(|| s0.clone()));
        let sview = tbl.scale_plane_view();
        let scales_buf = Self::wrap_mmap_view(dev, &tbl.mmap, sview);
        let mm: Vec<u32> = tbl
            .header
            .head_mult_mask
            .iter()
            .flat_map(|&(m, k)| [m, k])
            .collect();
        let ls: Vec<f32> = tbl
            .header
            .head_scale_lo_step
            .iter()
            .flat_map(|&(lo, st)| [lo, st])
            .collect();
        let mult_mask =
            dev.new_buffer_with_data(mm.as_ptr() as *const _, (mm.len() * 4) as u64, opt);
        let scale_lo_step =
            dev.new_buffer_with_data(ls.as_ptr() as *const _, (ls.len() * 4) as u64, opt);
        let mu_fp8 = dev.new_buffer_with_data(
            tbl.header.head_mean_fp8.as_ptr() as *const _,
            tbl.header.head_mean_fp8.len().max(16) as u64,
            opt,
        );
        let mu_scale = dev.new_buffer_with_data(
            tbl.header.head_mean_scale.as_ptr() as *const _,
            (tbl.header.head_mean_scale.len() * 4) as u64,
            opt,
        );
        let scales_delta = u32::try_from(sview.delta).expect("Q4PLES1 scales_delta exceeds u32");
        let total_rows =
            u32::try_from(tbl.header.total_rows).expect("Q4PLES1 total_rows exceeds u32");
        assert!(
            scales_delta.checked_add(total_rows).is_some(),
            "Q4PLES1 scales_delta + total_rows exceeds u32"
        );
        let code_bytes =
            u32::try_from(tbl.header.code_bytes).expect("Q4PLES1 code_bytes exceeds u32");
        let shard_rows = u32::try_from(tbl.shard_rows).expect("Q4PLES1 shard_rows exceeds u32");
        assert!(
            shard_rows.checked_mul(code_bytes).is_some(),
            "Q4PLES1 shard_rows * code_bytes exceeds u32"
        );
        Self {
            code_shards,
            scales_buf,
            scales_delta,
            mult_mask,
            scale_lo_step,
            mu_fp8,
            mu_scale,
            code_bytes,
            shard_rows,
            num_shards: u32::try_from(tbl.num_shards).expect("Q4PLES1 num_shards exceeds u32"),
            flags: tbl.header.flags,
            total_rows,
            weight_scale: tbl.header.weight_scale,
        }
    }
}
