//! ADR-0003 Metal Wave 6G-1 / Wave 6L-1 (`ERALLM_METAL_WAVE6_GDN_WY`, `auto` default-on via
//! `backend::prefill_auto` on eligible STQ; `0|1` raw env override): two-stage
//! FP16-staged / FP32-state Chunkwise WY MMA GDN prefill (`BT = 32`, `DB = 16`, `NT = 128`,
//! `DK = 128`, `DV = 128`, parameterized over `HK` / `HV`).
//!
//! Replaces the token-by-token scalar recurrence over the entire prefill chunk (`mc <= alloc_m <= 4096`):
//! 1. `k_gdn_conv_prep_w6g`: grid `(ceil(mc / 32), HV, 1) x 128` (`14.5 KiB` TGSM) fuses shift-register
//!    `conv4_pf + silu`, unit-norm FP16 `q` / `k` (written 1x per key-head), prefix-sum `exp2` decay with
//!    baseline-exact `exp(lg) == 0` resets, parallel block-8x8 FP32 triangular inversion `T = (I + A)^(-1)`,
//!    and register-cached MMA `W` (FP16 + per-row FP32 `w_sc`), `U` (FP32, per-8-row FP32 `vv_sc` staging),
//!    `M_qk` (FP16), plus bit-exact `cs_out` rolling on the final chunk.
//! 2. `k_gdn_pipe_recur_w6g`: grid `(DV / 16, HV, 1) x 128` (`2` SG-rows x `2` SG-cols, `12.2 KiB`
//!    TGSM) holds FP32 state `S` in `8` explicit SSA `simdgroup_float8x8` tiles (`s0..s7`, `16`
//!    FP32/lane, zero spill), computes `V_new`, `Y`, and `S` updates via `simdgroup_half8x8 -> float`
//!    MMA with direct `simdgroup_store` to FP32 `y_out`.
//!
//! Finite-range MMA contract (`mem_2f32b23a`): hot `simdgroup_half8x8 -> float` paths assume finite
//! activations / weights within FP16 normal range (`|x| <= 32768`); no synthetic extreme-value scalar
//! fallback loops are emitted.
//!
//! No-Silent-Fallback contract: strict raw env parse; off -> zero compile, zero alloc, byte-identical
//! baseline `gdnw.metal`. On -> conflicts rejected at preflight before locks, shape / bounds / loaded gates
//! rejected before `Ready`, and missing pipeline / scratch panics at dispatch.

pub mod msl;
pub use msl::wave6g_gdn_wy_library_src;

/// Env toggle (`auto` default-on via `backend::prefill_auto` on eligible STQ; strict raw `0|1` in low-level loader).
pub const ENV_W6G_GDN_WY: &str = "ERALLM_METAL_WAVE6_GDN_WY";
/// Chunk rows per threadgroup (`BT = 32`) for `k_gdn_conv_prep_w6g` and `k_gdn_pipe_recur_w6g`.
pub const W6G_BT: usize = 32;
/// 16-byte-aligned float stride per `(chunk, hv)` in `ginfo`
/// (`[glast, QSCALE*Gp[32], Gs[32], w_sc[32], pad[3]]`; `w_sc` at `65..97` = per-row FP32 `W` scale).
pub const W6G_GINFO_STRIDE: usize = 100;
/// Value-dimension rows per threadgroup (`DB = 16`) for `k_gdn_pipe_recur_w6g`.
pub const W6G_PIPE_DB: usize = 16;
/// Key head dimension supported by the kernels.
pub const W6G_DK: usize = 128;
/// Value head dimension supported by the kernels.
pub const W6G_DV: usize = 128;
/// Depthwise conv kernel width supported by the kernels.
pub const W6G_CONV_K: usize = 4;
/// Maximum allocated chunk rows (`alloc_m <= 4096`) supported by `W6gGdnPlan` and `W6gGdnScr`.
pub const W6G_MAX_ALLOC_M: usize = 4096;
/// Maximum supported value head count (`HV`, covers 35B `32` and 125B `48` with generous headroom).
pub const W6G_MAX_HV: usize = 256;
/// Threads per threadgroup for both Wave 6G/6J GDN kernels (`4` simdgroups x `32` lanes).
pub const W6G_THREADS: usize = 128;
/// Kernel 1: fused conv4 + silu + q/k L2 norm + g/beta + bit-exact `cs_out` roll.
pub const W6G_PREP_KERNEL: &str = "k_gdn_conv_prep_w6g";
/// Kernel 2: single-pass Chunkwise WY FP32-state recurrence (`BT = 32, DB = 16, NT = 128`).
pub const W6G_RECUR_KERNEL: &str = "k_gdn_pipe_recur_w6g";
/// Both Wave 6G/6J GDN kernels.
pub const W6G_KERNELS: [&str; 2] = [W6G_PREP_KERNEL, W6G_RECUR_KERNEL];

const ENV_PREFILL_PF: &str = "Q38_PREFILL_PF";
const ENV_FUSE: &str = "Q38_FUSE";
const ENV_MEGA: &str = "Q38_MEGA";
const ENV_GDN: &str = "Q38_GDN";

/// Checked byte sizes for the 6 Wave 6L-1 Chunked WY scratch buffers at `(hv, dk, dv, alloc_m)`:
/// `u` = FP32 `U[n_chunks, hv, BT, dv]`, `w` = FP16 `W[n_chunks, hv, BT, dk]`,
/// `qs` = FP16 `Q[n_chunks, <=hv, BT, dk]`, `kd` = FP16 `K[n_chunks, <=hv, BT, dk]`,
/// `mqk` = FP16 `M_qk[n_chunks, hv, BT, BT]`, `glast` = FP32 `ginfo[n_chunks, hv, W6G_GINFO_STRIDE]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct W6gGdnPlan {
    pub alloc_m: usize,
    pub n_chunks: usize,
    pub hv: usize,
    pub u_bytes: usize,
    pub w_bytes: usize,
    pub qs_bytes: usize,
    pub kd_bytes: usize,
    pub mqk_bytes: usize,
    pub glast_bytes: usize,
}

impl W6gGdnPlan {
    /// Overflow-checked scratch sizing for `1 <= alloc_m <= W6G_MAX_ALLOC_M`.
    pub fn new(hv: usize, dk: usize, dv: usize, alloc_m: usize) -> Result<Self, String> {
        if !(1..=W6G_MAX_ALLOC_M).contains(&alloc_m) {
            return Err(format!(
                "alloc_m={alloc_m} out of range 1..={W6G_MAX_ALLOC_M}"
            ));
        }
        if hv == 0 || hv > W6G_MAX_HV || dk != W6G_DK || dv != W6G_DV {
            return Err(format!(
                "unsupported GDN dims hv={hv} dk={dk} dv={dv} (need 1..={W6G_MAX_HV}, {W6G_DK}, {W6G_DV})"
            ));
        }
        let n_chunks = alloc_m.div_ceil(W6G_BT);
        let ch_h = n_chunks
            .checked_mul(hv)
            .ok_or_else(|| "n_chunks * hv overflow".to_string())?;
        let padded_mh = ch_h
            .checked_mul(W6G_BT)
            .ok_or_else(|| "n_chunks * hv * BT overflow".to_string())?;
        let mul_b = |a: usize, b: usize, elem: usize, label: &str| -> Result<usize, String> {
            a.checked_mul(b)
                .and_then(|v| v.checked_mul(elem))
                .ok_or_else(|| format!("{label} byte size overflow"))
        };
        let u_bytes = mul_b(padded_mh, dv, 4, "u_out")?;
        let w_bytes = mul_b(padded_mh, dk, 2, "w_out")?;
        let qs_bytes = mul_b(padded_mh, dk, 2, "q_out")?;
        let kd_bytes = mul_b(padded_mh, dk, 2, "k_out")?;
        let mqk_bytes = mul_b(padded_mh, W6G_BT, 2, "mqk_out")?.max(16);
        let glast_bytes = mul_b(ch_h, W6G_GINFO_STRIDE, 4, "ginfo_out")?.max(16);
        let _total = u_bytes
            .checked_add(w_bytes)
            .and_then(|v| v.checked_add(qs_bytes))
            .and_then(|v| v.checked_add(kd_bytes))
            .and_then(|v| v.checked_add(mqk_bytes))
            .and_then(|v| v.checked_add(glast_bytes))
            .ok_or_else(|| "total Wave 6G/6J scratch bytes overflow".to_string())?;
        Ok(Self {
            alloc_m,
            n_chunks,
            hv,
            u_bytes,
            w_bytes,
            qs_bytes,
            kd_bytes,
            mqk_bytes,
            glast_bytes,
        })
    }

    /// Whether scratch allocated for `alloc_m` rows with byte lengths `lens = [u, w, qs, kd, mqk, glast]`
    /// (`None` = missing) covers this plan. Rejects `self.alloc_m > alloc_m` explicitly: chunk-padded byte
    /// sizes alone would admit up to `BT - 1` rows past the allocated row contract.
    pub fn fits(&self, alloc_m: usize, lens: [Option<usize>; 6]) -> bool {
        let need = [
            self.u_bytes,
            self.w_bytes,
            self.qs_bytes,
            self.kd_bytes,
            self.mqk_bytes,
            self.glast_bytes,
        ];
        self.alloc_m <= alloc_m
            && lens
                .iter()
                .zip(need)
                .all(|(l, n)| l.is_some_and(|l| l >= n))
    }

    /// Total allocated bytes across all 6 buffers.
    pub fn total_bytes(&self) -> usize {
        self.u_bytes
            + self.w_bytes
            + self.qs_bytes
            + self.kd_bytes
            + self.mqk_bytes
            + self.glast_bytes
    }
}

/// Strict raw toggle parse (unset / `""` / `"0"` = off, `"1"` = on, anything else or non-UTF-8 = `Err`; no trim).
pub fn parse_toggle(raw: Result<String, std::env::VarError>) -> Result<bool, String> {
    crate::wave2::parse_flag_strict(ENV_W6G_GDN_WY, raw)
}

/// Env-only preflight (runs before `METAL_OPEN_LOCK` / `reap_quarantined_devices`). Returns the toggle; when on,
/// rejects `Q38_PREFILL_PF=0` (live or already latched), `Q38_MEGA`, `Q38_FUSE=0`, non-FP32 `Q38_GDN`, and
/// malformed `Q38_BMAX`.
pub fn preflight_env(
    get: impl Fn(&str) -> Result<String, std::env::VarError>,
    latched_pf: Option<bool>,
) -> Result<bool, String> {
    if !parse_toggle(get(ENV_W6G_GDN_WY))? {
        return Ok(false);
    }
    let e = |why: String| Err(format!("{ENV_W6G_GDN_WY}=1 {why}"));
    if latched_pf == Some(false) {
        return e(format!(
            "requires M2 `*_pf` prefill: this process already latched {ENV_PREFILL_PF}=0; restart it"
        ));
    }
    if get(ENV_PREFILL_PF).as_deref() == Ok("0") {
        return e(format!(
            "requires M2 `*_pf` prefill: {ENV_PREFILL_PF}=0 disables batched prefill"
        ));
    }
    if crate::run::mega_flag(get(ENV_MEGA)) {
        return e(format!("conflicts with the {ENV_MEGA} megakernel"));
    }
    if get(ENV_FUSE).as_deref() == Ok("0") {
        return e(format!("requires fused kernels: {ENV_FUSE}=0"));
    }
    match get(ENV_GDN) {
        Err(std::env::VarError::NotPresent) => {}
        Ok(ref v) if v == "f32r4" || v == "f32r8" => {}
        other => {
            return e(format!(
                "requires FP32 GDN state (f32r4 | f32r8): {ENV_GDN}={other:?}"
            ));
        }
    }
    crate::wave2::parse_bmax(get(crate::wave2::ENV_BMAX))
        .map_err(|why| format!("{ENV_W6G_GDN_WY}=1 {why}"))?;
    Ok(true)
}

/// Validate model GDN geometry supported by `wave6g_gdn_wy.metal` (parameterized over `HK` / `HV`, e.g. 35B
/// `16/32` and 125B `16/48`; fixed `DK = 128`, `DV = 128`, `conv_k = 4`).
pub fn validate_shape(cfg: &crate::model_cfg::ModelCfg) -> Result<(), String> {
    let (hk, hv, dk, dv, ck) = (
        cfg.gdn_kh,
        cfg.gdn_vh,
        cfg.gdn_kd,
        cfg.gdn_vd_head,
        cfg.gdn_conv_k,
    );
    if dk != W6G_DK || dv != W6G_DV || ck != W6G_CONV_K {
        return Err(format!(
            "needs gdn_kd={W6G_DK}, gdn_vd_head={W6G_DV}, gdn_conv_k={W6G_CONV_K} (got {dk}, {dv}, {ck})"
        ));
    }
    if hk == 0 || hv == 0 || hv > W6G_MAX_HV || hv % hk != 0 {
        return Err(format!(
            "needs 0 < gdn_kh <= gdn_vh <= {W6G_MAX_HV} with gdn_vh % gdn_kh == 0 (got hk={hk}, hv={hv})"
        ));
    }
    Ok(())
}

/// Checked `u64` / `usize` index bounds for `proj`, `y`, `S`, `cs`, and WY scratch at `rows` rows.
pub fn index_bounds(cfg: &crate::model_cfg::ModelCfg, rows: usize) -> Result<(), String> {
    validate_shape(cfg)?;
    let _ = W6gGdnPlan::new(cfg.gdn_vh, cfg.gdn_kd, cfg.gdn_vd_head, rows)?;
    let key = (cfg.gdn_kh as u128).checked_mul(cfg.gdn_kd as u128);
    let gy = (cfg.gdn_vh as u128).checked_mul(cfg.gdn_vd_head as u128);
    let ch = key
        .and_then(|k| k.checked_mul(2))
        .and_then(|k2| gy.and_then(|g| k2.checked_add(g)));
    let gproj = ch
        .and_then(|c| gy.and_then(|g| c.checked_add(g)))
        .and_then(|cg| {
            (cfg.gdn_vh as u128)
                .checked_mul(2)
                .and_then(|ab| cg.checked_add(ab))
        });
    let checks = [
        ("proj", gproj.and_then(|p| p.checked_mul(rows as u128))),
        ("y", gy.and_then(|g| g.checked_mul(rows as u128))),
        ("S", gy.and_then(|g| g.checked_mul(cfg.gdn_kd as u128))),
        ("cs", ch.and_then(|c| c.checked_mul(3))),
    ];
    for (name, elems) in checks {
        let bytes = elems.and_then(|n| n.checked_mul(4));
        if bytes.is_none_or(|b| b > u64::MAX as u128) {
            return Err(format!("64-bit MSL offset bound exceeded for {name}"));
        }
    }
    Ok(())
}

/// Pure open check: `Ok(None)` when off; when on validates env preflight, GDN shape, batched prefill rows
/// (`2..=W6G_MAX_ALLOC_M`), scratch sizing, and returns the raw `Q38_BMAX` (reusing `pre_bmax` if already pinned).
pub fn open_check_at(
    on: bool,
    cfg: &crate::model_cfg::ModelCfg,
    (chunk_m, tail_merge_max): (usize, usize),
    get: impl Fn(&str) -> Result<String, std::env::VarError>,
    latched_pf: Option<bool>,
    pre_bmax: Option<usize>,
) -> Result<Option<usize>, String> {
    if !on {
        return Ok(None);
    }
    let e = |why: String| format!("{ENV_W6G_GDN_WY}=1 {why}");
    if !preflight_env(&get, latched_pf)? {
        return Err(e(format!(
            "open check: {ENV_W6G_GDN_WY} is no longer set to 1"
        )));
    }
    validate_shape(cfg).map_err(|why| e(format!("unsupported model shape: {why}")))?;
    let raw_bmax = match pre_bmax {
        Some(b) => b,
        None => crate::wave2::parse_bmax(get(crate::wave2::ENV_BMAX)).map_err(e)?,
    };
    let alloc_m = crate::wave2::prefill_alloc_rows_for(chunk_m, tail_merge_max, true);
    if alloc_m <= 1 {
        return Err(e(format!(
            "needs batched prefill (chunk rows > 1, got chunk_m={chunk_m} tail_merge_max={tail_merge_max})"
        )));
    }
    index_bounds(cfg, alloc_m).map_err(e)?;
    Ok(Some(raw_bmax))
}

/// Pure loaded-model gate: rejects any condition that would bypass batched prefill, missing GDN layers,
/// missing compiled Wave 6G-1 pipelines, or missing / short scratch before `Ready` / device lease.
pub fn loaded_gate(
    on: bool,
    batch_unmet: Option<&str>,
    has_gdn: bool,
    has_pipelines: bool,
    scratch_ok: bool,
) -> Result<(), String> {
    if !on {
        return Ok(());
    }
    if let Some(why) = batch_unmet {
        return Err(format!(
            "{ENV_W6G_GDN_WY}=1 requires batched prefill: {why}"
        ));
    }
    if !has_gdn {
        return Err(format!(
            "{ENV_W6G_GDN_WY}=1 requires at least one GDN layer"
        ));
    }
    if !has_pipelines {
        return Err(format!(
            "{ENV_W6G_GDN_WY}=1 missing compiled Wave 6G-1 pipeline"
        ));
    }
    if !scratch_ok {
        return Err(format!(
            "{ENV_W6G_GDN_WY}=1 missing or short Wave 6G-1 GDN WY scratch"
        ));
    }
    Ok(())
}

/// Live batch-prefill guard for `spec_exec::w6_batch_gate` (never silently degrades to `en.step`).
pub(crate) fn w6g_batch_gate(on: bool, batch_unmet: Option<&'static str>) -> Result<(), String> {
    loaded_gate(on, batch_unmet, true, true, true)
}

/// Live loaded-model gate for `spec_exec::w6_open_gate` (runs before `Ready` / device lease).
pub(crate) fn w6g_open_gate(
    model: &crate::run::Model,
    batch_unmet: Option<&'static str>,
) -> Result<(), String> {
    let on = model.s.w6g_gdn.on;
    let has_gdn = model
        .layers
        .iter()
        .any(|l| matches!(l.mix, crate::eng::Mix::Gdn { .. }));
    let has_pipelines =
        model.k.has_pipeline(W6G_PREP_KERNEL) && model.k.has_pipeline(W6G_RECUR_KERNEL);
    let cfg = crate::model_cfg::global_cfg();
    let scratch_ok = !on
        || W6gGdnPlan::new(
            cfg.gdn_vh,
            cfg.gdn_kd,
            cfg.gdn_vd_head,
            model.s.prefill_rows,
        )
        .is_ok_and(|p| model.s.w6g_gdn.covers(&p));
    loaded_gate(on, batch_unmet, has_gdn, has_pipelines, scratch_ok)
}

/// Live open check inside `METAL_OPEN_LOCK` (before any q38c global is mutated); chains `bmax_raw` pin.
pub(crate) fn w6g_open(
    on: bool,
    cfg: &crate::model_cfg::ModelCfg,
    rows: (usize, usize),
    w6: crate::wave2::Wave6aCfg,
) -> erallm_runtime::Result<crate::wave2::Wave6aCfg> {
    let pre = w6.bmax_raw;
    let raw = open_check_at(
        on,
        cfg,
        rows,
        |k| std::env::var(k),
        crate::prefill::prefill_pf_latched(),
        pre,
    )
    .map_err(erallm_runtime::RuntimeError::Config)?;
    Ok(crate::wave2::Wave6aCfg {
        bmax_raw: pre.or(raw),
        ..w6
    })
}

/// Validate and encode the Wave 6J-1 single-pass software-pipelined GDN prefill
/// (`k_gdn_conv_prep_w6g` -> `k_gdn_pipe_recur_w6g`, grid `(DV / 16, HV, 1) x 128`).
/// Panics on any unmet contract (never falls back to `k_gdn_prefill_pf_fp32_r4`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_pipe_gdn<'a>(
    mut next_enc: impl FnMut(&str) -> &'a metal::ComputeCommandEncoderRef,
    pipes: (
        Option<&metal::ComputePipelineState>,
        Option<&metal::ComputePipelineState>,
    ),
    w6g: &crate::eng::W6gGdnScr,
    (proj, y_out): (&metal::BufferRef, &metal::BufferRef),
    a: &metal::BufferRef,
    (cw, al, dt): (u64, u64, u64),
    sf: &metal::BufferRef,
    cs: &[metal::Buffer; 6],
    (in_cs, out_cs): (usize, usize),
    mt: usize,
    pf_on: bool,
) {
    let fail = |why: String| -> ! {
        panic!("ADR-0003 Wave 6J-1 GDN pipelined prefill ({ENV_W6G_GDN_WY}=1, mt={mt}): {why}; refusing fallback")
    };
    if !w6g.on || !pf_on || in_cs == out_cs {
        fail(format!(
            "invalid state on={} pf_on={pf_on} cs=({in_cs},{out_cs})",
            w6g.on
        ));
    }
    let (Some(prep_pso), Some(recur_pso)) = pipes else {
        fail("GDN pipelined pipeline missing".into());
    };
    if mt > w6g.alloc_m {
        fail(format!(
            "mt={mt} exceeds allocated scratch rows alloc_m={}",
            w6g.alloc_m
        ));
    }
    let cfg = crate::model_cfg::global_cfg();
    let plan =
        W6gGdnPlan::new(cfg.gdn_vh, cfg.gdn_kd, cfg.gdn_vd_head, mt).unwrap_or_else(|e| fail(e));
    if !w6g.covers(&plan) {
        fail(format!(
            "scratch short for mt={mt} (alloc_m={}, need {} B)",
            w6g.alloc_m,
            plan.total_bytes()
        ));
    }
    let (Some(u), Some(w), Some(qs), Some(kd), Some(mqk), Some(glast)) =
        (&w6g.u, &w6g.w, &w6g.qs, &w6g.kd, &w6g.mqk, &w6g.glast)
    else {
        fail("GDN scratch buffer missing".into());
    };
    let (mc_u32, hv) = (mt as u32, cfg.gdn_vh as u64);
    let tg = metal::MTLSize::new(W6G_THREADS as u64, 1, 1);
    {
        let e = next_enc(W6G_PREP_KERNEL);
        e.set_compute_pipeline_state(prep_pso);
        let prep_bufs: [(&metal::BufferRef, u64); 12] = [
            (proj, 0),
            (a, cw),
            (a, al),
            (a, dt),
            (&*cs[in_cs], 0),
            (&*cs[out_cs], 0),
            (&**u, 0),
            (&**w, 0),
            (&**qs, 0),
            (&**kd, 0),
            (&**mqk, 0),
            (&**glast, 0),
        ];
        for (i, (b, o)) in prep_bufs.into_iter().enumerate() {
            e.set_buffer(i as u64, Some(b), o);
        }
        e.set_bytes(12, 4, &mc_u32 as *const u32 as *const _);
        e.dispatch_thread_groups(metal::MTLSize::new(mt.div_ceil(W6G_BT) as u64, hv, 1), tg);
    }
    {
        let e = next_enc(W6G_RECUR_KERNEL);
        e.set_compute_pipeline_state(recur_pso);
        let recur_bufs: [&metal::BufferRef; 8] =
            [&**u, &**w, &**qs, &**kd, &**mqk, &**glast, sf, y_out];
        for (i, b) in recur_bufs.into_iter().enumerate() {
            e.set_buffer(i as u64, Some(b), 0);
        }
        e.set_bytes(8, 4, &mc_u32 as *const u32 as *const _);
        e.dispatch_thread_groups(
            metal::MTLSize::new((W6G_DV / W6G_PIPE_DB) as u64, hv, 1),
            tg,
        );
    }
}

#[cfg(test)]
mod tests;
#[cfg(all(test, target_os = "macos"))]
mod tests_gpu;
