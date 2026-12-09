//! ADR-0003 Metal Wave 6I-1 (`ERALLM_METAL_WAVE6_MPS_PF=1`, default off): opt-in
//! `MPSMatrixMultiplication` prefill path accelerating STQ K6 dense projections and HC2 prefill
//! (`mt >= 64`) on Apple Silicon matrix hardware (`FP16 x FP16 -> FP32`).
//!
//! No-Silent-Fallback contract:
//! - Strict raw exact-match env parse (`NotPresent / "" / "0"` = off, `"1"` = on, no `.trim()`).
//! - Invalid / non-UTF-8 values and env conflicts fail with `RuntimeError::Config` BEFORE
//!   `METAL_OPEN_LOCK` and `reap_quarantined_devices()`.
//! - Requires STQ checkpoint, M2 `*_pf` prefill, and `ERALLM_METAL_WAVE6_HC_PF=1`.
//! - Explicitly rejects `ERALLM_METAL_WAVE6_K6_SMAT=1`, `ERALLM_METAL_PREFILL_UNPACK_K6=1`, and
//!   `ERALLM_METAL_WAVE6_DENSE_SMEM=1`.
//! - When off: zero compilation, zero allocation, zero dispatch changes.
//! - When on: unsupported shapes, short chunks (`max_chunk < 64`), missing scratch or pipelines
//!   fail fast (`RuntimeError::Config` at open, `panic!` at dispatch); `mt < 64` tail chunks keep
//!   the existing K6 / Wave 6C paths.

pub mod ffi;
pub mod msl;

use std::collections::HashMap;

use erallm_runtime::{Result, RuntimeError};
use metal::{Buffer, BufferRef, CommandBufferRef, CompileOptions, ComputePipelineState, Device};

use crate::backend::spec_runtime::ENV_WAVE6_HC_PF;
use crate::hc2m16::wave6_hc::{validate_shape as validate_hc_shape, WR_NORM as HC_WR_NORM};
use crate::hc2m16::wave6_hc_cfg::{check_capacity as hc_check_capacity, w6c_max_chunk_rows};
use crate::model_cfg::ModelCfg;
use crate::stq_kern::wave6d_cfg::{w6d_dense_projs_u128, DenseProj128, ENV_W6D_K6_SMAT};
use crate::wave2::{
    env_value, parse_bmax, parse_flag, parse_flag_strict, prefill_alloc_rows_for,
    w6_moe_alloc_rows, Wave2Cfg, Wave6aCfg, ENV_BMAX, ENV_UNPACK_K6, ENV_W6_DENSE_SMEM,
};

pub use msl::wave6i_mps_pf_library_src;

/// Opt-in toggle (strict raw `0|1`, default off).
pub const ENV_WAVE6_MPS_PF: &str = "ERALLM_METAL_WAVE6_MPS_PF";
/// Minimum logical prefill chunk rows routed to `MPSMatrixMultiplication` (`mt < 64` keeps existing paths).
pub const MPS_PF_MIN_M: usize = 64;
/// Maximum allocated chunk rows supported by `MpsPfPlan` / `MpsPfScr`.
pub const MPS_PF_MAX_ALLOC_M: usize = crate::prefill::PREFILL_M_MAX;

/// Standalone `wave6i_mps_pf.metal` kernel names.
pub const K_K6_PRE: &str = "k_stq_k6_h128_pre_w6i";
/// Wave 6M `K <= 512` variant of `K_K6_PRE` (one SIMD-group per row, bit-identical `xo` / `xsc`).
pub const K_K6_PRE_SG: &str = "k_stq_k6_h128_pre_sg_w6m";
pub const K_K6_UNPACK: &str = "k_stq_k6_unpack_f16_w6i";
pub const K_K6_POST: &str = "k_stq_k6_post_h128_w6i";
pub const K_K6_SMAT: &str = "k_stq_k6_smat_w6i";
pub const K_HC_UNPACK: &str = "k_hc_unpack_a8_f16_w6i";
pub const K_HC_SILU: &str = "k_hc_w6i_silu_h16";
pub const K_HC_MIX_INJ: &str = "k_hc_w6i_mix_inj";
pub const K_HC_DOWN_SMAT: &str = "k_hc_down_smat_w6i";
pub const K_HC_UP_MIX: &str = "k_hc_up_mix_inj_w6i";
pub const K_A8_H16_PF: &str = "k_a8_h16_pf_w6i";

/// Required threadgroup thread counts for all 11 kernels in `wave6i_mps_pf.metal`.
pub const MPS_PF_KERNELS: [(&str, u64); 11] = [
    (K_K6_PRE, 256),
    (K_K6_PRE_SG, 256),
    (K_K6_UNPACK, 256),
    (K_K6_POST, 128),
    (K_K6_SMAT, 256),
    (K_HC_UNPACK, 256),
    (K_HC_SILU, 256),
    (K_HC_MIX_INJ, 256),
    (K_HC_DOWN_SMAT, 128),
    (K_HC_UP_MIX, 128),
    (K_A8_H16_PF, 256),
];

/// Wave 6K-1 all-SMAT K6 routing predicate under `ERALLM_METAL_WAVE6_MPS_PF=1`: ALL 128-aligned
/// K6 prefill shapes run fused TGSM-staged `k_stq_k6_smat_w6i` (zero MPS encoder switches, zero
/// `K_K6_UNPACK`/`K_K6_POST`, zero `inner_f32` DRAM round-trips, and sustained GPU clocks).
pub const fn k6_use_smat(_k: usize, _n: usize) -> bool {
    true
}

const ENV_PREFILL_PF: &str = "Q38_PREFILL_PF";
const ENV_FUSE: &str = "Q38_FUSE";
const ENV_MEGA: &str = "Q38_MEGA";
const ENV_GDN: &str = "Q38_GDN";
const ENV_HC2: &str = "Q38_HC2";
const ENV_HC2MMA: &str = "Q38_HC2MMA";

/// Checked byte plan for the Wave 6I-1 MPS prefill scratch buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MpsPfPlan {
    pub alloc_m: usize,
    pub stq_dense_k_max: usize,
    pub stq_dense_n_max: usize,
    pub stq_dense_max_elems: usize,
    pub w_f16_bytes: usize,
    pub inner_f32_bytes: usize,
    pub ref_w_f16_bytes: usize,
    pub ref_inner_f32_bytes: usize,
    pub xp_f16_bytes: usize,
    pub xsc_f32_bytes: usize,
}

/// Every STQ dense K6 projection in prefill (including PLE KV when `ple_layer_ids` is non-empty).
fn all_dense_projs_u128(cfg: &ModelCfg) -> std::result::Result<(Vec<DenseProj128>, u128), String> {
    let (mut projs, mut kmax) = w6d_dense_projs_u128(cfg)?;
    if !cfg.ple_layer_ids.is_empty() {
        let d = cfg.d as u128;
        let ple_d = cfg.ple_dim as u128;
        let hc = cfg.hc as u128;
        let h = hc
            .checked_mul(d)
            .ok_or_else(|| "PLE h = hc * d overflows u128".to_string())?;
        let ple_kv_n = hc
            .checked_add(1)
            .and_then(|v| v.checked_mul(d))
            .ok_or_else(|| "PLE (hc + 1) * d overflows u128".to_string())?;
        projs.push(("PLE k", ple_d, h, ple_d, ple_kv_n, 0));
        projs.push(("PLE v", ple_d, d, ple_d, ple_kv_n, h));
        kmax = kmax.max(ple_d);
    }
    Ok((projs, kmax))
}

/// Validate model geometry for `ERALLM_METAL_WAVE6_MPS_PF=1` (K6 dense + HC2 shapes & 16B alignment).
pub fn validate_shape(cfg: &ModelCfg) -> std::result::Result<(), String> {
    validate_hc_shape(cfg.d, cfg.hc_lr, cfg.hc)?;
    let (projs, _) = all_dense_projs_u128(cfg)?;
    for (name, k, n, xs, ys, yo) in projs {
        if k == 0 || n == 0 || k % 128 != 0 || n % 128 != 0 {
            return Err(format!(
                "Wave 6I MPS prefill requires 128-aligned positive dims for {name} (got K={k}, N={n})"
            ));
        }
        if xs < k || xs % 4 != 0 {
            return Err(format!(
                "Wave 6I MPS prefill requires x_stride >= K and 4-aligned for {name} (got x_stride={xs}, K={k})"
            ));
        }
        let y_end = yo
            .checked_add(n)
            .ok_or_else(|| format!("Wave 6I MPS prefill {name} y_col_off + N overflow"))?;
        if y_end > ys {
            return Err(format!(
                "Wave 6I MPS prefill {name} y_col_off({yo}) + N({n}) > y_stride({ys})"
            ));
        }
        if k > u32::MAX as u128
            || n > u32::MAX as u128
            || xs > u32::MAX as u128
            || ys > u32::MAX as u128
            || yo > u32::MAX as u128
        {
            return Err(format!(
                "Wave 6I MPS prefill {name} scalar dims exceed u32::MAX"
            ));
        }
    }
    Ok(())
}

impl MpsPfPlan {
    /// Overflow-checked scratch sizing for `1 <= alloc_m <= MPS_PF_MAX_ALLOC_M`.
    pub fn new(cfg: &ModelCfg, alloc_m: usize) -> std::result::Result<Self, String> {
        if !(1..=MPS_PF_MAX_ALLOC_M).contains(&alloc_m) {
            return Err(format!(
                "{ENV_WAVE6_MPS_PF}=1: alloc_m={alloc_m} out of range 1..={MPS_PF_MAX_ALLOC_M}"
            ));
        }
        validate_shape(cfg)?;
        let (projs, kmax) = all_dense_projs_u128(cfg)?;
        let mut n_max = 0u128;
        let mut max_elems = 0u128;
        for (name, k, n, _, _, _) in &projs {
            let elems = k
                .checked_mul(*n)
                .ok_or_else(|| format!("{ENV_WAVE6_MPS_PF}=1: {name} K*N overflows u128"))?;
            n_max = n_max.max(*n);
            max_elems = max_elems.max(elems);
        }
        let (d, low, m) = (cfg.d as u128, cfg.hc_lr as u128, alloc_m as u128);
        let mul = |a: u128, b: u128, l: &str| {
            a.checked_mul(b)
                .ok_or_else(|| format!("{ENV_WAVE6_MPS_PF}=1: {l} overflows u128"))
        };
        let fh = mul(4, d, "4*d")?;
        let hc_w_elems = mul(fh, low, "4*d*low")?;
        let w_f16_u128 = mul(max_elems.max(hc_w_elems), 2, "mps_w_f16 bytes")?;
        let inner_n = n_max.max(fh).max(low);
        let inner_f32_u128 = mul(mul(m, inner_n, "mps_inner_f32")?, 4, "mps_inner_f32 bytes")?;
        let xp_f16_u128 = mul(mul(m, kmax, "xp_f16")?, 2, "xp_f16 bytes")?;
        // HC2 per-(token, group) FP32 scales m_sc[M, FLOW / 64] share xsc_f32 with the K6 row scales.
        let hc_msc_u128 = mul(mul(m, low / 64, "hc m_sc")?, 4, "hc m_sc bytes")?;
        let xsc_f32_u128 = mul(m, 4, "xsc_f32 bytes")?.max(hc_msc_u128).max(16);
        let to_usize = |label: &str, v: u128| -> std::result::Result<usize, String> {
            if v > u64::MAX as u128 {
                return Err(format!("{ENV_WAVE6_MPS_PF}=1: {label} exceeds u64::MAX"));
            }
            usize::try_from(v)
                .map_err(|_| format!("{ENV_WAVE6_MPS_PF}=1: {label} exceeds usize::MAX"))
        };
        let ref_w_f16_bytes = to_usize("mps_w_f16", w_f16_u128)?;
        let ref_inner_f32_bytes = to_usize("mps_inner_f32", inner_f32_u128)?;
        let xp_f16_bytes = to_usize("xp_f16", xp_f16_u128)?;
        let xsc_f32_bytes = to_usize("xsc_f32", xsc_f32_u128)?;
        ref_w_f16_bytes
            .checked_add(ref_inner_f32_bytes)
            .and_then(|v| v.checked_add(xsc_f32_bytes))
            .ok_or_else(|| format!("{ENV_WAVE6_MPS_PF}=1: total scratch bytes overflow"))?;
        Ok(Self {
            alloc_m,
            stq_dense_k_max: to_usize("stq_dense_k_max", kmax)?,
            stq_dense_n_max: to_usize("stq_dense_n_max", n_max)?,
            stq_dense_max_elems: to_usize("stq_dense_max_elems", max_elems)?,
            w_f16_bytes: 0,
            inner_f32_bytes: 0,
            ref_w_f16_bytes,
            ref_inner_f32_bytes,
            xp_f16_bytes,
            xsc_f32_bytes,
        })
    }

    /// Total newly allocated production scratch bytes (`xsc_f32`; legacy MPS scratch = 0 B).
    pub fn total_new_bytes(&self) -> usize {
        self.w_f16_bytes + self.inner_f32_bytes + self.xsc_f32_bytes
    }
}

/// Strict raw toggle parse (`NotPresent / "" / "0"` = off, `"1"` = on, no trimming, rejects non-UTF-8).
pub fn parse_toggle(
    raw: std::result::Result<String, std::env::VarError>,
) -> std::result::Result<bool, String> {
    parse_flag_strict(ENV_WAVE6_MPS_PF, raw)
}

/// Pre-lock env preflight (runs inside `metal_env_from_env` BEFORE `METAL_OPEN_LOCK` and
/// `reap_quarantined_devices()`). Rejects malformed values, missing `ERALLM_METAL_WAVE6_HC_PF=1`,
/// conflicting K6 prefill toggles, and incompatible M2/HC2/batched-prefill env settings.
pub fn preflight_env(
    get: impl Fn(&str) -> std::result::Result<String, std::env::VarError>,
    hc_pf: bool,
    latched_pf: Option<bool>,
) -> std::result::Result<bool, String> {
    if !parse_toggle(get(ENV_WAVE6_MPS_PF))? {
        return Ok(false);
    }
    let e = |why: String| Err(format!("{ENV_WAVE6_MPS_PF}=1 {why}"));
    if !hc_pf {
        return e(format!(
            "requires {ENV_WAVE6_HC_PF}=1 (HC2 MPS prefill shares k_hc_w6_wr_norm and tail < 64 path)"
        ));
    }
    if parse_flag_strict(ENV_W6D_K6_SMAT, get(ENV_W6D_K6_SMAT))? {
        return e(format!(
            "conflicts with {ENV_W6D_K6_SMAT}=1 (exclusive K6 prefill paths)"
        ));
    }
    let unpack_raw = env_value(ENV_UNPACK_K6, get(ENV_UNPACK_K6))?;
    if parse_flag(ENV_UNPACK_K6, unpack_raw.as_deref())? {
        return e(format!(
            "conflicts with {ENV_UNPACK_K6}=1 (exclusive K6 prefill paths)"
        ));
    }
    if parse_flag_strict(ENV_W6_DENSE_SMEM, get(ENV_W6_DENSE_SMEM))? {
        return e(format!(
            "conflicts with {ENV_W6_DENSE_SMEM}=1 (exclusive K6 prefill paths)"
        ));
    }
    if latched_pf == Some(false) {
        return e(format!(
            "requires M2 `*_pf` prefill: this process already latched {ENV_PREFILL_PF}=0; restart it"
        ));
    }
    if get(ENV_PREFILL_PF).as_deref() == Ok("0") {
        return e(format!(
            "requires M2 `*_pf` prefill: {ENV_PREFILL_PF}=0 disables batched *_pf dispatch"
        ));
    }
    if get(ENV_FUSE).as_deref() == Ok("0") {
        return e(format!("requires fused kernels: {ENV_FUSE}=0"));
    }
    if get(ENV_MEGA).is_ok_and(|v| v != "0") {
        return e(format!("conflicts with {ENV_MEGA} megakernel"));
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
    if get(ENV_HC2).as_deref() == Ok("0")
        || get(ENV_HC2MMA).as_deref() == Ok("0")
        || get(ENV_HC2MMA).as_deref() == Ok("2")
    {
        return e(format!(
            "requires MMA8 HC2 weights ({ENV_HC2} != 0 and {ENV_HC2MMA} != 0/2)"
        ));
    }
    parse_bmax(get(ENV_BMAX)).map_err(|why| format!("{ENV_WAVE6_MPS_PF}=1 {why}"))?;
    if !ffi::mps_classes_available() {
        return e(
            "requires MetalPerformanceShaders framework (MPSMatrix* classes unavailable)".into(),
        );
    }
    Ok(true)
}

/// Pure open check (under `METAL_OPEN_LOCK`, before any `q38c` global mutation).
#[allow(clippy::too_many_arguments)]
pub fn open_check_at(
    on: bool,
    hc_pf: bool,
    cfg: &ModelCfg,
    (chunk_m, tail_merge_max): (usize, usize),
    w2: &Wave2Cfg,
    w6: &Wave6aCfg,
    get: impl Fn(&str) -> std::result::Result<String, std::env::VarError>,
    latched_pf: Option<bool>,
    pre_bmax: Option<usize>,
) -> std::result::Result<Option<usize>, String> {
    if !on {
        return Ok(None);
    }
    let e = |why: String| format!("{ENV_WAVE6_MPS_PF}=1 {why}");
    if !hc_pf {
        return Err(e(format!("requires {ENV_WAVE6_HC_PF}=1")));
    }
    if w6.w6d.k6_smat || w2.unpack_k6 || w6.dense_smem {
        return Err(e(format!(
            "conflicts with {ENV_W6D_K6_SMAT}=1 / {ENV_UNPACK_K6}=1 / {ENV_W6_DENSE_SMEM}=1"
        )));
    }
    if latched_pf == Some(false) || get(ENV_PREFILL_PF).as_deref() == Ok("0") {
        return Err(e(format!(
            "requires M2 `*_pf` prefill ({ENV_PREFILL_PF} != 0)"
        )));
    }
    let alloc_m = prefill_alloc_rows_for(chunk_m, tail_merge_max, true);
    let max_m = w6c_max_chunk_rows(chunk_m, tail_merge_max, alloc_m);
    if max_m < MPS_PF_MIN_M {
        return Err(e(format!(
            "needs prefill chunk rows >= {MPS_PF_MIN_M} (chunk={chunk_m} + tail_merge_max={tail_merge_max} reaches at most {max_m} rows and would silently bypass MPS)"
        )));
    }
    let raw_bmax = match pre_bmax {
        Some(b) => b,
        None => parse_bmax(get(ENV_BMAX)).map_err(e)?,
    };
    let m_cap = w6_moe_alloc_rows(alloc_m, crate::eng::MMAX.max(raw_bmax));
    let _ = MpsPfPlan::new(cfg, alloc_m)?;
    crate::hc2m16::wave6_hc_cfg::index_bounds(cfg.d, cfg.hc_lr, m_cap).map_err(e)?;
    Ok(Some(raw_bmax))
}

/// Live open check called from `step_support::load_model_under_lock` before `mark_entering_load`.
pub(crate) fn w6i_open(
    on: bool,
    hc_pf: bool,
    cfg: &ModelCfg,
    rows: (usize, usize),
    w2: &Wave2Cfg,
    w6: Wave6aCfg,
) -> Result<Wave6aCfg> {
    let pre = w6.bmax_raw;
    let raw = open_check_at(
        on,
        hc_pf,
        cfg,
        rows,
        w2,
        &w6,
        |k| std::env::var(k),
        crate::prefill::prefill_pf_latched(),
        pre,
    )
    .map_err(RuntimeError::Config)?;
    Ok(Wave6aCfg {
        bmax_raw: pre.or(raw),
        ..w6
    })
}

/// Pure batch-prefill guard (refuses token-by-token `en.step` degradation when MPS prefill is active).
pub fn w6i_batch_gate(
    on: bool,
    batch_unmet: Option<&'static str>,
) -> std::result::Result<(), String> {
    if !on {
        return Ok(());
    }
    if let Some(why) = batch_unmet {
        return Err(format!(
            "{ENV_WAVE6_MPS_PF}=1 requires batched prefill: {why}"
        ));
    }
    Ok(())
}

/// Opt-in Wave 6I-1 / 6K-1 prefill state stored on `Scr::mps_pf` (`None` when disabled).
pub struct MpsPfScr {
    pub alloc_m: usize,
    pub w_f16: Option<Buffer>,
    pub inner_f32: Option<Buffer>,
    pub xsc_f32: Buffer,
    ps: HashMap<String, ComputePipelineState>,
    gemm_cache: ffi::MpsGemmCache,
    dev: Device,
}

impl MpsPfScr {
    /// Compile `wave6i_mps_pf.metal` and allocate the reusable GPU-private scratch buffers.
    pub fn try_new(
        dev: &Device,
        cfg: &ModelCfg,
        alloc_m: usize,
    ) -> std::result::Result<Self, String> {
        if !ffi::mps_supports_device(dev) {
            return Err(format!(
                "{ENV_WAVE6_MPS_PF}=1: Metal device does not support MetalPerformanceShaders (MPSSupportsMTLDevice=NO)"
            ));
        }
        let plan = MpsPfPlan::new(cfg, alloc_m)?;
        let opts = CompileOptions::new();
        opts.set_fast_math_enabled(false);
        let src = wave6i_mps_pf_library_src(cfg);
        let lib = dev
            .new_library_with_source(&src, &opts)
            .map_err(|e| format!("{ENV_WAVE6_MPS_PF}=1 MSL compile failed: {e}"))?;
        let mut ps = HashMap::with_capacity(MPS_PF_KERNELS.len());
        for (name, need) in MPS_PF_KERNELS {
            let f = lib
                .get_function(name, None)
                .map_err(|e| format!("{ENV_WAVE6_MPS_PF}=1 function `{name}` missing: {e}"))?;
            let p = dev
                .new_compute_pipeline_state_with_function(&f)
                .map_err(|e| format!("{ENV_WAVE6_MPS_PF}=1 pipeline `{name}` failed: {e}"))?;
            let max_tg = p.max_total_threads_per_threadgroup();
            if max_tg < need {
                return Err(format!(
                    "{ENV_WAVE6_MPS_PF}=1 `{name}`: max_total_threads_per_threadgroup ({max_tg}) < {need}"
                ));
            }
            ps.insert(name.to_string(), p);
        }
        let xsc_f32 =
            ffi::try_new_private_buffer(dev, plan.xsc_f32_bytes.max(16) as u64, "mps_xsc_f32")
                .map_err(|e| format!("{ENV_WAVE6_MPS_PF}=1: {e}"))?;
        Ok(Self {
            alloc_m,
            w_f16: None,
            inner_f32: None,
            xsc_f32,
            ps,
            gemm_cache: ffi::MpsGemmCache::new(),
            dev: dev.to_owned(),
        })
    }

    /// Look up a compiled Wave 6I-1 pipeline; panics instead of falling back if missing.
    pub fn pipe(&self, name: &str) -> &ComputePipelineState {
        self.ps.get(name).unwrap_or_else(|| {
            panic!("{ENV_WAVE6_MPS_PF}=1: pipeline `{name}` missing; refusing silent fallback")
        })
    }

    /// Step-transient scratch buffers for `scr_transient_bufs` / `MTLResidencySet` / `memrep`.
    pub fn bufs(&self) -> Vec<&Buffer> {
        self.w_f16
            .iter()
            .chain(self.inner_f32.iter())
            .chain(std::iter::once(&self.xsc_f32))
            .collect()
    }

    /// Encode `C[m, n] (FP32) = A[m, k] (FP16) * B[n, k]^T (FP16)` onto `cb` (fail-fast on error).
    pub fn encode_gemm_nt_f16_f32(
        &self,
        cb: &CommandBufferRef,
        dims: (usize, usize, usize),
        a: (&BufferRef, u64),
        b: (&BufferRef, u64),
        c: (&BufferRef, u64),
    ) {
        self.gemm_cache
            .encode_gemm_nt_f16_f32(&self.dev, cb, dims, a, b, c)
            .unwrap_or_else(|e| panic!("{ENV_WAVE6_MPS_PF}=1 MPS GEMM failed: {e}"));
    }

    /// Encode `C[m, n] (FP16) = A[m, k] (FP16) * B[n, k]^T (FP16)` onto `cb` (fail-fast on error).
    pub fn encode_gemm_nt_f16_f16(
        &self,
        cb: &CommandBufferRef,
        dims: (usize, usize, usize),
        a: (&BufferRef, u64),
        b: (&BufferRef, u64),
        c: (&BufferRef, u64),
    ) {
        self.gemm_cache
            .encode_gemm_nt_f16_f16(&self.dev, cb, dims, a, b, c)
            .unwrap_or_else(|e| panic!("{ENV_WAVE6_MPS_PF}=1 MPS FP16 GEMM failed: {e}"));
    }

    /// Checked `u32` ABI conversion for `encode_k6_smat` (fail-fast on any dim / stride / offset > `u32::MAX` or odd `IT`).
    pub(crate) fn checked_k6_smat_abi(
        k: usize,
        n: usize,
        mt: usize,
        x_stride: usize,
        y_stride: usize,
        y_col_off: usize,
    ) -> std::result::Result<([u32; 3], [u32; 4]), String> {
        if k == 0 || n == 0 || k % 32 != 0 || n % 128 != 0 {
            return Err(format!("{ENV_WAVE6_MPS_PF}=1: K_K6_SMAT requires K % 32 == 0 and N % 128 == 0, got K={k} N={n}"));
        }
        let u = |l: &str, v: usize| {
            u32::try_from(v).map_err(|_| format!("{ENV_WAVE6_MPS_PF}=1: {l}={v} exceeds u32::MAX"))
        };
        let _ = u("N", n)?;
        let (k32, m32, xs32) = (u("K", k)?, u("M", mt)?, u("x_stride", x_stride)?);
        let (it32, ot32) = (u("IT", k / 16)?, u("OT", n / 16)?);
        Ok((
            [k32, m32, xs32],
            [
                it32,
                ot32,
                u("y_stride", y_stride)?,
                u("y_col_off", y_col_off)?,
            ],
        ))
    }

    /// Encode fused K6 SMAT (`k_stq_k6_h128_pre_w6i` -> `k_stq_k6_smat_w6i`) on the
    /// active compute encoder (row-scaled FP16 input via `xsc_f32`, zero encoder switch, zero unpack/post).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_k6_smat<'a>(
        &self,
        mut next_enc: impl FnMut(&str) -> &'a metal::ComputeCommandEncoderRef,
        stq_xp: &BufferRef,
        a: &BufferRef,
        m: &crate::eng::StqM,
        x: (&BufferRef, u64),
        (x_stride, x_ksliced): (usize, bool),
        y: (&BufferRef, u64),
        (y_stride, y_col_off): (usize, usize),
        mt: usize,
    ) {
        let need_xsc = mt.checked_mul(4).expect("xsc bytes overflow") as u64;
        assert!(
            need_xsc <= self.xsc_f32.length(),
            "{ENV_WAVE6_MPS_PF}=1: mps.xsc_f32 {} B < {need_xsc} B for SMAT mt={mt}",
            self.xsc_f32.length()
        );
        let ([k32, m32, xs32], [it32, ot32, ys32, yo32]) =
            Self::checked_k6_smat_abi(m.k, m.n, mt, x_stride, y_stride, y_col_off)
                .unwrap_or_else(|e| panic!("{e}"));
        {
            // Wave 6M: K <= 512 pre is launch-bound at 1 row / TG; `K_K6_PRE_SG` runs 8 rows / TG (1 SG each).
            let (kn, tgs) = if m.k <= 512 {
                (K_K6_PRE_SG, mt.div_ceil(8))
            } else {
                (K_K6_PRE, mt)
            };
            let e = next_enc(kn);
            e.set_compute_pipeline_state(self.pipe(kn));
            e.set_buffer(0, Some(x.0), x.1);
            e.set_buffer(1, Some(a), m.suh);
            e.set_buffer(2, Some(stq_xp), 0);
            e.set_buffer(3, Some(&self.xsc_f32), 0);
            let cfg = [k32, m32, xs32, x_ksliced as u32];
            e.set_bytes(4, 16, cfg.as_ptr() as *const _);
            e.dispatch_thread_groups(
                metal::MTLSize::new(tgs as u64, 1, 1),
                metal::MTLSize::new(256, 1, 1),
            );
        }
        {
            let e = next_enc(K_K6_SMAT);
            e.set_compute_pipeline_state(self.pipe(K_K6_SMAT));
            e.set_buffer(0, Some(a), m.trellis);
            e.set_buffer(1, Some(stq_xp), 0);
            e.set_buffer(2, Some(a), m.svh);
            e.set_buffer(3, Some(&self.xsc_f32), 0);
            e.set_buffer(4, Some(y.0), y.1);
            let (swap, nb, mb) = (m.n <= 640, (m.n / 128) as u64, mt.div_ceil(64) as u64);
            let (dims, opts) = ([it32, ot32, m32, ys32], [yo32, swap as u32, 0u32, 0u32]);
            e.set_bytes(5, 16, dims.as_ptr() as *const _);
            e.set_bytes(6, 16, opts.as_ptr() as *const _);
            let (gx, gy) = if swap { (mb, nb) } else { (nb, mb) };
            e.dispatch_thread_groups(
                metal::MTLSize::new(gx, gy, 1),
                metal::MTLSize::new(256, 1, 1),
            );
        }
    }

    /// Encode Wave 6J-1 FP16 `simdgroup_half8x8 -> FP32` affine-8 prefill GEMM (`k_a8_h16_pf_w6i`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_a8_h16_pf<'a>(
        &self,
        mut next_enc: impl FnMut(&str) -> &'a metal::ComputeCommandEncoderRef,
        a: &BufferRef,
        m: &crate::eng::M,
        x: (&BufferRef, u64),
        x_stride: usize,
        y: (&BufferRef, u64),
        (y_stride, y_col_off): (usize, usize),
        mt: usize,
    ) {
        ffi::check_a8_h16_pf_args(
            m,
            (a.length(), x.0.length(), y.0.length()),
            (x.1, y.1),
            (x_stride, y_stride, y_col_off),
            mt,
        )
        .unwrap_or_else(|e| panic!("{ENV_WAVE6_MPS_PF}=1: {e}"));
        let gs_shift: u32 = if m.gs == 64 { 6 } else { 7 };
        let e = next_enc(K_A8_H16_PF);
        e.set_compute_pipeline_state(self.pipe(K_A8_H16_PF));
        e.set_buffer(0, Some(a), m.q);
        e.set_buffer(1, Some(a), m.sb);
        e.set_buffer(2, Some(x.0), x.1);
        e.set_buffer(3, Some(y.0), y.1);
        let dims = [m.n as u32, m.k as u32, mt as u32, y_stride as u32];
        let opts = [y_col_off as u32, x_stride as u32, gs_shift, 0u32];
        e.set_bytes(4, 16, dims.as_ptr() as *const _);
        e.set_bytes(5, 16, opts.as_ptr() as *const _);
        e.dispatch_thread_groups(
            metal::MTLSize::new(m.n.div_ceil(64) as u64, mt.div_ceil(64) as u64, 1),
            metal::MTLSize::new(256, 1, 1),
        );
    }
}

fn check_stq_mat_k6(label: &str, m: crate::eng::StqM) -> std::result::Result<(), String> {
    if m.rate_n != 96 || m.k == 0 || m.n == 0 || m.k % 128 != 0 || m.n % 128 != 0 {
        return Err(format!(
            "{ENV_WAVE6_MPS_PF}=1: {label} unsupported STQ shape (rate_n={}, K={}, N={})",
            m.rate_n, m.k, m.n
        ));
    }
    Ok(())
}

/// Fail-fast dispatch gate: returns `None` when `on == false`, `Some(scr)` when `on && Some`,
/// and panics (zero silent fallback) if `on == true` while `MpsPfScr` is missing.
pub fn require_scr<'a>(on: bool, scr: Option<&'a MpsPfScr>, site: &str) -> Option<&'a MpsPfScr> {
    if !on {
        return None;
    }
    Some(scr.unwrap_or_else(|| {
        panic!("{ENV_WAVE6_MPS_PF}=1: MpsPfScr missing at {site}; refusing silent fallback")
    }))
}

/// Open-time binding & loaded-model gate (runs before `promote_ready` / lease acquisition).
/// Compiles `wave6i_mps_pf.metal`, allocates `MpsPfScr`, registers buffers with `residency`,
/// and attaches `model.s.mps_pf_on = true` + `model.s.mps_pf = Some(scr)` ONLY when `on == true`.
pub(crate) fn bind(
    on: bool,
    model: &mut crate::run::Model,
    mtp: Option<&crate::mtp::Mtp>,
    has_gdn_pf: bool,
) -> Result<()> {
    model.s.mps_pf_on = on;
    if !on {
        return Ok(());
    }
    let cfg = crate::model_cfg::global_cfg();
    let cfg_err = |msg: String| RuntimeError::Config(msg);
    if !crate::eng::stq_on() {
        return Err(cfg_err(format!(
            "{ENV_WAVE6_MPS_PF}=1 requires a trellis-w15 STQ checkpoint"
        )));
    }
    if !model.s.w6c_hc_pf || !model.k.has_pipeline(HC_WR_NORM) {
        return Err(cfg_err(format!(
            "{ENV_WAVE6_MPS_PF}=1 requires active {ENV_WAVE6_HC_PF}=1 (`{HC_WR_NORM}`)"
        )));
    }
    if model.s.w6d.k6_smat || model.s.w2cfg.unpack_k6 || model.s.w6cfg.dense_smem {
        return Err(cfg_err(format!(
            "{ENV_WAVE6_MPS_PF}=1 conflicts with {ENV_W6D_K6_SMAT}=1 / {ENV_UNPACK_K6}=1 / {ENV_W6_DENSE_SMEM}=1"
        )));
    }
    let gdn_fp32 = model.k.gdn.as_ref().is_some_and(|g| g.0 == "fp32");
    if !crate::prefill::prefill_pf_on()
        || !model.k.fuse
        || !model.k.hc2
        || !crate::eng::hc2mma_on()
        || crate::eng::hc2mma_v2()
        || model.k.mega.is_some()
        || !gdn_fp32
        || !has_gdn_pf
    {
        return Err(cfg_err(format!(
            "{ENV_WAVE6_MPS_PF}=1 requires M2 `*_pf` batched prefill, FP32 GDN, fused HC2 MMA8, and GDN prefill pipeline"
        )));
    }
    let alloc_m = model.s.prefill_rows.max(crate::prefill::prefill_m());
    if alloc_m < MPS_PF_MIN_M {
        return Err(cfg_err(format!(
            "{ENV_WAVE6_MPS_PF}=1 requires allocated prefill rows >= {MPS_PF_MIN_M} (got {alloc_m})"
        )));
    }
    let plan = MpsPfPlan::new(cfg, alloc_m).map_err(cfg_err)?;
    if (model.s.stq_xp.length() as usize) < plan.xp_f16_bytes {
        return Err(cfg_err(format!(
            "{ENV_WAVE6_MPS_PF}=1: s.stq_xp capacity {} B < {} B needed for {alloc_m} rows",
            model.s.stq_xp.length(),
            plan.xp_f16_bytes
        )));
    }
    hc_check_capacity(cfg.d, cfg.hc_lr, alloc_m, &model.s.w6c_scr_bytes()).map_err(cfg_err)?;
    if model.layers.is_empty() {
        return Err(cfg_err(format!(
            "{ENV_WAVE6_MPS_PF}=1 requires at least one decoder layer"
        )));
    }
    for (idx, ly) in model.layers.iter().enumerate() {
        if !(ly.ha.cm && ly.hm.cm)
            || ly.stq_pe.is_none()
            || !ly.rtr.as_ref().is_some_and(|r| r.bits == 16)
        {
            return Err(cfg_err(format!(
                "{ENV_WAVE6_MPS_PF}=1: layer {idx} missing MMA8 HC2, STQ MoE pool, or 16-bit router"
            )));
        }
        match (&ly.mix, ly.stq_gdn, ly.stq_attn) {
            (crate::eng::Mix::Gdn { .. }, Some(sg), None) => {
                check_stq_mat_k6("gdn.qkv", sg.qkv).map_err(cfg_err)?;
                check_stq_mat_k6("gdn.z", sg.z).map_err(cfg_err)?;
                check_stq_mat_k6("gdn.out", sg.out).map_err(cfg_err)?;
            }
            (crate::eng::Mix::Attn { ix, .. }, None, Some(sa)) => {
                check_stq_mat_k6("attn.q", sa.q).map_err(cfg_err)?;
                check_stq_mat_k6("attn.k", sa.k).map_err(cfg_err)?;
                check_stq_mat_k6("attn.v", sa.v).map_err(cfg_err)?;
                check_stq_mat_k6("attn.out", sa.out).map_err(cfg_err)?;
                if let Some(sm) = ix.as_ref().and_then(|w| w.stq) {
                    check_stq_mat_k6("attn.ix", sm).map_err(cfg_err)?;
                }
            }
            _ => {
                return Err(cfg_err(format!(
                    "{ENV_WAVE6_MPS_PF}=1: layer {idx} missing STQ K6 mixer projections"
                )));
            }
        }
        if let Some(sh) = ly.stq_shx {
            check_stq_mat_k6("shx.gate", sh.gate).map_err(cfg_err)?;
            check_stq_mat_k6("shx.up", sh.up).map_err(cfg_err)?;
            check_stq_mat_k6("shx.down", sh.down).map_err(cfg_err)?;
        }
        if let Some((sk, sv)) = ly.ple.as_ref().and_then(|p| p.stq_kv) {
            check_stq_mat_k6("ple.k", sk).map_err(cfg_err)?;
            check_stq_mat_k6("ple.v", sv).map_err(cfg_err)?;
        }
    }
    if let Some(m) = mtp {
        let ly = &m.layer;
        if ly.stq_attn.is_some()
            && ly.stq_pe.is_some()
            && ly.rtr.as_ref().is_some_and(|r| r.bits == 16)
        {
            if !(ly.ha.cm && ly.hm.cm) {
                return Err(cfg_err(format!(
                    "{ENV_WAVE6_MPS_PF}=1: MTP layer missing MMA8 HC2 weights"
                )));
            }
            if let Some(sa) = ly.stq_attn {
                check_stq_mat_k6("mtp.attn.q", sa.q).map_err(cfg_err)?;
                check_stq_mat_k6("mtp.attn.k", sa.k).map_err(cfg_err)?;
                check_stq_mat_k6("mtp.attn.v", sa.v).map_err(cfg_err)?;
                check_stq_mat_k6("mtp.attn.out", sa.out).map_err(cfg_err)?;
            }
            if let Some(sh) = ly.stq_shx {
                check_stq_mat_k6("mtp.shx.gate", sh.gate).map_err(cfg_err)?;
                check_stq_mat_k6("mtp.shx.up", sh.up).map_err(cfg_err)?;
                check_stq_mat_k6("mtp.shx.down", sh.down).map_err(cfg_err)?;
            }
        }
    }
    let scr = MpsPfScr::try_new(&model.dev, cfg, alloc_m).map_err(RuntimeError::Config)?;
    if let Some(res) = model.residency.as_mut() {
        res.add_bufs(&scr.bufs());
    }
    model.s.mps_pf = Some(scr);
    Ok(())
}

#[cfg(test)]
mod tests;
#[cfg(all(test, target_os = "macos"))]
mod tests_gpu;
