//! ADR-0003 Metal Wave 6H decode SOTA toggle (`ERALLM_METAL_WAVE6_DECODE`, default `Auto` on eligible STQ):
//! strict raw env parsing, pre-lock conflict checks, open-time model/shape/bounds gates,
//! and self-contained `wave6h_decode.metal` library assembly.
use crate::backend::spec_runtime::{parse_tri_flag, Tri};
use crate::model_cfg::ModelCfg;
use crate::stq_kern::{k6_split_k, STQ_EGU_GU_SK};
use crate::wave2::parse_flag_strict;
use erallm_runtime::{Result, RuntimeError};

pub use super::msl_wave6h_hc2::{hc2_mo_tgs, hc2_mo_threads, hc2_nd_tgs, hc2_nd_threads};
pub use super::msl_wave6h_k6::{
    k6_mma_cfg, k6_mma_name, k6_mma_threads, k6_qkvix_threads, k6_qkvz_threads, K6Kind, K6MmaCfg,
};

pub const ENV_W6H_DECODE: &str = "ERALLM_METAL_WAVE6_DECODE";

#[path = "msl_wave6h_ple.rs"]
mod ple;
pub use ple::W6H_PLE_KC;
/// Wave 6L-2 opt-in MMA8 K6 decode (`k_stq_k6_*_w6h_mma_m*` + `k_stq_k6_sk_w6h_m*`); requires `ENV_W6H_DECODE=1`.
pub const ENV_W6H_DECODE_MMA: &str = "ERALLM_METAL_WAVE6_DECODE_MMA";

/// Validated per-open Wave 6H toggles returned by [`preflight`] and threaded explicitly through the open path
/// (`load_model_under_lock` -> `wave3::open_w6h` (Wave 3 QSA kernels + split scratch + QSA shape gate) -> [`bind`] ->
/// `W6hScr::try_new`). No process-global state: each open uses only the value its own preflight returned.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Wave6hCfg {
    /// `ERALLM_METAL_WAVE6_DECODE`: `Auto` (default ON on eligible STQ) | `Off` | `On`.
    pub decode: Tri,
    /// `ERALLM_METAL_WAVE6_DECODE_MMA=1` (only with explicit `decode == Tri::On`).
    pub mma: bool,
}

/// Both Wave 6H toggles forced off (the baseline).
pub const WAVE6H_OFF: Wave6hCfg = Wave6hCfg {
    decode: Tri::Off,
    mma: false,
};

/// Default Wave 6H toggles (`ERALLM_METAL_WAVE6_DECODE` unset / `""` -> `Auto`, `MMA` off).
pub const WAVE6H_AUTO: Wave6hCfg = Wave6hCfg {
    decode: Tri::Auto,
    mma: false,
};

/// Strict raw parse + pre-lock env conflict validation (pure: never panics, never touches files, locks or any
/// process-global state; the result depends only on `get`).
///
/// Under `Tri::On` (`=1`), any incompatible legacy env override fails closed with `RuntimeError::Config`.
/// Under `Tri::Auto` (unset / `""`), any incompatible legacy env override demotes `decode` to `Tri::Off`.
pub fn preflight(
    get: impl Fn(&str) -> std::result::Result<String, std::env::VarError>,
) -> Result<Wave6hCfg> {
    let decode =
        parse_tri_flag(ENV_W6H_DECODE, get(ENV_W6H_DECODE)).map_err(RuntimeError::Config)?;
    let mma = parse_flag_strict(ENV_W6H_DECODE_MMA, get(ENV_W6H_DECODE_MMA))
        .map_err(RuntimeError::Config)?;
    if mma && decode != Tri::On {
        return Err(RuntimeError::Config(format!(
            "{ENV_W6H_DECODE_MMA}=1 requires {ENV_W6H_DECODE}=1"
        )));
    }
    if decode == Tri::Off {
        return Ok(WAVE6H_OFF);
    }
    let is_zero = |k: &str| matches!(get(k).as_deref(), Ok("0"));
    let is_eq = |k: &str, v: &str| matches!(get(k).as_deref(), Ok(x) if x == v);
    let conflict: Option<String> = if is_zero("Q38_FUSE") {
        Some(format!("{ENV_W6H_DECODE}=1 requires Q38_FUSE != 0"))
    } else if (decode == Tri::On && is_eq("Q38_MEGA", "1"))
        || (decode == Tri::Auto && crate::run::mega_flag(get("Q38_MEGA")))
    {
        Some(format!("{ENV_W6H_DECODE}=1 conflicts with Q38_MEGA=1"))
    } else if is_zero("Q38_HC2") || is_zero("Q38_HC2MMA") || is_eq("Q38_HC2MMA", "2") {
        Some(format!(
            "{ENV_W6H_DECODE}=1 requires MMA8 HC2 weights (Q38_HC2 != 0 and Q38_HC2MMA != 0/2)"
        ))
    } else if is_zero("Q38_K6_GEMV") || is_zero("Q38_K6_SPLITK") || is_zero("Q38_EGU_SPLIT") {
        Some(format!(
            "{ENV_W6H_DECODE}=1 conflicts with Q38_K6_GEMV=0 / Q38_K6_SPLITK=0 / Q38_EGU_SPLIT=0"
        ))
    } else {
        None
    };
    if let Some(msg) = conflict {
        return match decode {
            Tri::On => Err(RuntimeError::Config(msg)),
            Tri::Auto => Ok(WAVE6H_OFF),
            Tri::Off => Ok(WAVE6H_OFF),
        };
    }
    Ok(Wave6hCfg { decode, mma })
}

/// Pure store-level STQ resolution (`Tri::On` fails closed on non-STQ; `Tri::Auto` demotes to `Tri::Off`).
pub fn resolve_store_gate(mode: Tri, is_stq: bool) -> Result<Tri> {
    match mode {
        Tri::Off => Ok(Tri::Off),
        Tri::On => {
            if !is_stq {
                Err(RuntimeError::Config(format!(
                    "{ENV_W6H_DECODE}=1 requires a trellis-w15 STQ checkpoint"
                )))
            } else {
                Ok(Tri::On)
            }
        }
        Tri::Auto => Ok(if is_stq { Tri::Auto } else { Tri::Off }),
    }
}

/// Pure Recipe B resolution: `Tri::Auto` demotes to `Tri::Off` on zero-centred / raw-dense checkpoints, while
/// `Tri::On` stays `Tri::On` so `validate_recipe_b_kernels` fails closed with `RuntimeError::Config`.
pub const fn resolve_recipe_b(mode: Tri, zero_centred: bool, raw_dense: bool) -> Tri {
    if matches!(mode, Tri::Auto) && (zero_centred || raw_dense) {
        Tri::Off
    } else {
        mode
    }
}

/// Split-K factor for fused `sh.gate + sh.up` (`2 * nblk` blocks share the GPU, so half of `k6_split_k`
/// saturates 40 cores while halving `k_stq_k6_shgu_sact_w6h` partial reads; identical across `M = 1..6`).
pub fn shgu_split_k(d: usize, sh_inter: usize) -> usize {
    (k6_split_k(d, sh_inter) / 2).max(1)
}

/// Threads per TG of `k_plekv_w6h_m{m}` (8 SGs x 8 rows = 64 rows/TG, identical across `M = 1..6`; any
/// `K % 64 == 0`, see [`ple_kv_bounds`]).
pub fn ple_threads() -> u64 {
    256
}

/// Grid `x` of `k_plekv_w6h_m{m}` for `n` output rows (`n % 64 == 0`).
pub fn ple_tgs(n: usize) -> usize {
    n.div_ceil(64)
}

/// Pure-CPU `ModelCfg` shape gate for `ERALLM_METAL_WAVE6_DECODE` (`M = 1..=6`), checked before `wave3::open_w6h`
/// so `Tri::Auto` skips W6H QSA plumbing on unsupported model geometries.
pub fn validate_shape_cfg(cfg: &ModelCfg) -> std::result::Result<(), String> {
    if cfg.d == 0 || cfg.d % 256 != 0 {
        return Err(format!(
            "{ENV_W6H_DECODE}=1 requires d > 0 and d % 256 == 0 (got d={})",
            cfg.d
        ));
    }
    if cfg.inter == 0 || cfg.inter % 128 != 0 {
        return Err(format!(
            "{ENV_W6H_DECODE}=1 requires inter > 0 and inter % 128 == 0 (got inter={})",
            cfg.inter
        ));
    }
    if cfg.sh_inter == 0 || cfg.sh_inter % 128 != 0 || cfg.sh_inter > 1024 {
        return Err(format!(
            "{ENV_W6H_DECODE}=1 requires 0 < sh_inter <= 1024 and sh_inter % 128 == 0 (got sh_inter={})",
            cfg.sh_inter
        ));
    }
    if cfg.hc != 4 || cfg.hc_lr == 0 || cfg.hc_lr % 64 != 0 {
        return Err(format!(
            "{ENV_W6H_DECODE}=1 requires hc == 4 and hc_lr % 64 == 0 (got hc={}, hc_lr={})",
            cfg.hc, cfg.hc_lr
        ));
    }
    if !matches!(cfg.ne, 256 | 512) {
        return Err(format!(
            "{ENV_W6H_DECODE}=1 requires ne in {{256, 512}} (got ne={})",
            cfg.ne
        ));
    }
    if cfg.topk == 0 || cfg.topk > 10 || (cfg.d / 128) % STQ_EGU_GU_SK != 0 {
        return Err(format!(
            "{ENV_W6H_DECODE}=1 requires 1 <= topk <= 10 and (d/128) % {STQ_EGU_GU_SK} == 0 (got topk={}, d={})",
            cfg.topk, cfg.d
        ));
    }
    for (name, n) in [
        ("gdn_ch", cfg.gdn_ch()),
        ("gdn_vd", cfg.gdn_vd()),
        ("qsa_qrows", cfg.qsa_qrows()),
        ("qsa_kvrows", cfg.qsa_kvrows()),
        ("idx_qk_out", cfg.idx_qk_out()),
    ] {
        if n == 0 || n % 128 != 0 {
            return Err(format!(
                "{ENV_W6H_DECODE}=1 requires {name} > 0 and divisible by 128 (got {n})"
            ));
        }
    }
    Ok(())
}

/// Pure-CPU shape & buffer capacity gate for `ERALLM_METAL_WAVE6_DECODE=1` (`M = 1..=6`).
pub fn validate_shape(cfg: &ModelCfg, stq_k6p_bytes: usize) -> std::result::Result<(), String> {
    validate_shape_cfg(cfg)?;
    let sk = shgu_split_k(cfg.d, cfg.sh_inter);
    let need_bytes = 2usize
        .checked_mul(6)
        .and_then(|v| v.checked_mul(sk))
        .and_then(|v| v.checked_mul(cfg.sh_inter))
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| format!("{ENV_W6H_DECODE}=1: shgu split-K scratch size overflow"))?;
    if need_bytes > stq_k6p_bytes {
        return Err(format!(
            "{ENV_W6H_DECODE}=1: stq_k6p buffer ({stq_k6p_bytes} B) < shgu split-K need ({need_bytes} B)"
        ));
    }
    Ok(())
}

/// Complete list of `(kernel_name, required_threads_per_tg)` in `wave6h_decode.metal`.
pub fn kernel_specs() -> Vec<(String, u64)> {
    let mut out = Vec::with_capacity(96);
    for m in 1..=6usize {
        out.push((format!("k_stq_k6_qkvz_w6h_m{m}"), k6_qkvz_threads(m)));
        out.push((format!("k_stq_k6_qkvix_w6h_m{m}"), k6_qkvix_threads(m)));
        out.push((format!("k_stq_k6_shgu_sk_w6h_m{m}"), 256));
        for kind in [K6Kind::Qkvz, K6Kind::Qkvix, K6Kind::ShguSk, K6Kind::Sk] {
            out.push((k6_mma_name(kind, m), k6_mma_threads(kind, m)));
        }
        out.push((format!("k_stq_k6_shdn_sk4_w6h_m{m}"), 256));
        out.push((format!("k_rtr_bf16_u4_w6h_m{m}"), 256));
        out.push((format!("k_hc2_nd_a8_w6h_m{m}"), hc2_nd_threads(m)));
        out.push((format!("k_hc2_mo_a8_w6h_m{m}"), hc2_mo_threads(m)));
    }
    out.push(("k_stq_k6_red_hc_write_w6h".to_string(), 128));
    out.push(("k_stq_hc_write_w6h".to_string(), 128));
    out.push(("k_rtr_topk_w6h".to_string(), 256));
    out.push(("k_stq_egu_gu_w6h_m1".to_string(), 128));
    out.push(("k_stq_edn_rag_w6h_m1".to_string(), 256));
    out.push(("k_stq_moe_plan_w6h".to_string(), 512));
    out.push(("k_stq_egu_gu_w6h_rag".to_string(), 128));
    out.push(("k_stq_edn_rag_w6h_rag".to_string(), 256));
    out.push(("k_moe_write_w6h".to_string(), 256));
    out.extend((1..=6).map(|m| (format!("k_plekv_w6h_m{m}"), ple_threads())));
    out
}

/// Assemble the standalone `wave6h_decode.metal` library (0-GPU testable; exported by `audit.rs`).
pub fn library(cfg: &ModelCfg) -> String {
    use std::fmt::Write as _;
    let mut s = String::with_capacity(96 * 1024);
    let (d, inter, sh_i, ne, topk) = (cfg.d, cfg.inter, cfg.sh_inter, cfg.ne, cfg.topk);
    let (it_d, ot_i, d_h128, i_h128) = (cfg.d_t16(), cfg.i_t16(), cfg.d_h128(), cfg.i_h128());
    let gu_tiles = it_d * ot_i;
    let probit_consts = crate::probit::consts_msl(cfg);
    write!(
        s,
        r#"#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant constexpr float STQ_INV_SQRT128 = 0.08838834764831845f;
constant constexpr uint STQ_WINDOW_MASK = 0x7FFFu;
constant constexpr uint STQ_D = {d}u;
constant constexpr uint STQ_I = {inter}u;
constant constexpr uint STQ_SH_I = {sh_i}u;
constant constexpr uint STQ_IT_D = {it_d}u;
constant constexpr uint STQ_OT_I = {ot_i}u;
constant constexpr uint STQ_D_H128 = {d_h128}u;
constant constexpr uint STQ_I_H128 = {i_h128}u;
constant constexpr uint STQ_GU_TILES = {gu_tiles}u;
constant constexpr uint STQ_NUM_EXPERTS = {ne}u;
constant constexpr uint STQ_TOPK = {topk}u;{probit_consts}
constant constexpr uint STQ_MAX_SLOTS = 6u * STQ_TOPK;
constant constexpr uint STQ_MOE_MAX_TASKS = 64u;

struct stq_hash_row {{ uint mult; uint mask; }};
static inline constexpr stq_hash_row stq_hash_row_at(uint n) {{
  switch (n) {{
"#,
    )
    .unwrap();
    for (i, &(mult, mask)) in crate::stq::TRELLIS_W15.iter().enumerate() {
        let n = crate::stq::TRELLIS_W15_N_LO + 2 * i;
        writeln!(s, "    case {n}u: return {{0x{mult:08X}u, 0x{mask:08X}u}};").unwrap();
    }
    s.push_str(
        r#"    default: return {0u, 0u};
  }
}

template<uint N>
__attribute__((always_inline)) static inline half2 stq_unscaled_n(uint2 cw) {
  constexpr stq_hash_row r = stq_hash_row_at(N);
  static_assert(r.mult != 0u, "SPEC1-w15 row missing");
  cw &= uint2(STQ_WINDOW_MASK);
  const half4 h = as_type<half4>((cw * uint2(r.mult)) & uint2(r.mask));
  return half2(h.x + h.y, h.z + h.w);
}

static inline constexpr uint stq_end(uint N, uint j) { return ((j + 1u) * N) >> 4u; }
static inline constexpr uint stq_lane_sh(uint N, uint j) { return (N >> 1u) - stq_end(N, j); }

template<uint SH>
__attribute__((always_inline)) static inline uint stq_word_at(uint2 bits) {
  if (SH == 0u) {
    return bits.x;
  } else if (SH <= 16u) {
    return bits.x >> (SH & 31u);
  } else if (SH < 32u) {
    return (bits.x >> (SH & 31u)) | (bits.y << ((32u - SH) & 31u));
  } else {
    return bits.y >> ((SH - 32u) & 31u);
  }
}

__attribute__((always_inline)) static inline float4 stq_h128_simd(float4 v, ushort lane) {
  #pragma clang loop unroll(full)
  for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    const float p0 = simd_shuffle_xor(v.x, bit);
    const float p1 = simd_shuffle_xor(v.y, bit);
    const float p2 = simd_shuffle_xor(v.z, bit);
    const float p3 = simd_shuffle_xor(v.w, bit);
    const bool lower = (lane & bit) == 0u;
    v.x = lower ? (v.x + p0) : (p0 - v.x);
    v.y = lower ? (v.y + p1) : (p1 - v.y);
    v.z = lower ? (v.z + p2) : (p2 - v.z);
    v.w = lower ? (v.w + p3) : (p3 - v.w);
  }
  const float s0 = v.x + v.y, s1 = v.x - v.y;
  const float s2 = v.z + v.w, s3 = v.z - v.w;
  return float4((s0 + s2) * STQ_INV_SQRT128, (s1 + s3) * STQ_INV_SQRT128,
                (s0 - s2) * STQ_INV_SQRT128, (s1 - s3) * STQ_INV_SQRT128);
}

struct StqExpertMeta {
  ushort rate_n;
  ushort group_idx;
  ushort local_e;
  ushort _pad;
  ulong trellis_u16_off;
  ulong suh_off;
  ulong svh_off;
};

struct StqMoeTask {
  uint eid;
  uint count;
  uint slot0;
  uint slot1;
};

__attribute__((always_inline)) static inline uint w6h_live(uint width, uint masked, device const uint* ctl) {
  return (masked != 0u && ctl[3] != 0u) ? min(ctl[3], width) : width;
}
"#,
    );
    s.push_str(super::msl_wave6d_smat::W6D_K6_BL_SRC);
    s.push_str(&super::msl_wave6e::wave6h_readers());
    super::msl_wave6h_moe::emit_topk_helper(&mut s, cfg);
    super::msl_wave6h_k6::emit(&mut s, cfg.probit.is_some());
    ple::emit(&mut s);
    super::msl_wave6h_moe::emit(&mut s, cfg);
    super::msl_wave6h_hc2::emit(&mut s, cfg);
    s
}

/// Checkpoint-level STQ prerequisite gate run before `METAL_OPEN_LOCK`.
#[cfg(target_os = "macos")]
pub fn store_gate(mode: Tri, store: &crate::st::Store) -> Result<Tri> {
    if mode == Tri::Off {
        return Ok(Tri::Off);
    }
    resolve_store_gate(mode, crate::eng::is_stq_store(store))
}

#[cfg(target_os = "macos")]
fn check_bind_eligible(
    cfg: &ModelCfg,
    model: &crate::run::Model,
    mtp: Option<&crate::mtp::Mtp>,
) -> std::result::Result<(), String> {
    if !crate::eng::stq_on()
        || !model.k.fuse
        || !model.k.hc2
        || model.k.mega.is_some()
        || !crate::eng::hc2mma_on()
        || crate::eng::hc2mma_v2()
        || !crate::eng::k6_gemv_on()
        || !crate::eng::k6_splitk_on()
        || !crate::eng::egu_split_on()
    {
        return Err(format!(
            "{ENV_W6H_DECODE}=1 requires STQ + Q38_FUSE + Q38_HC2 + Q38_HC2MMA=1 + K6 GEMV/SplitK + EGU split (no Q38_MEGA)"
        ));
    }
    validate_shape(cfg, model.s.stq_k6p.length() as usize)?;
    for (idx, ly) in model.layers.iter().enumerate() {
        let mix_ok = match (&ly.mix, ly.stq_gdn, ly.stq_attn) {
            (crate::eng::Mix::Gdn { ab, .. }, Some(sg), None) => {
                let ab_ok = ab
                    .as_ref()
                    .is_some_and(|m| m.n == 2 * cfg.gdn_vh && m.k == cfg.d);
                sg.qkv.rate_n == 96 && sg.z.rate_n == 96 && sg.out.rate_n == 96 && ab_ok
            }
            (crate::eng::Mix::Attn { ix, .. }, None, Some(sa)) => {
                let ix_ok = ix
                    .as_ref()
                    .and_then(|w| w.stq)
                    .map_or(true, |sm| sm.rate_n == 96 && sm.k == cfg.d);
                sa.q.rate_n == 96
                    && sa.k.rate_n == 96
                    && sa.v.rate_n == 96
                    && sa.out.rate_n == 96
                    && ix_ok
            }
            _ => false,
        };
        let sh_ok = ly.stq_shx.is_some_and(|sh| {
            sh.gate.rate_n == 96
                && sh.up.rate_n == 96
                && sh.down.rate_n == 96
                && sh.gate.n == cfg.sh_inter
                && sh.up.n == cfg.sh_inter
        });
        let rtr_ok = ly.rtr.as_ref().is_some_and(|r| r.bits == 16);
        let hc_ok = ly.ha.cm && ly.hm.cm;
        if ly.stq_pe.is_none() || !mix_ok || !sh_ok || !rtr_ok || !hc_ok {
            return Err(format!(
                "{ENV_W6H_DECODE}=1: layer {idx} missing required STQ/16-bit router/MMA8 HC2 tensors"
            ));
        }
    }
    if let Some(m) = mtp {
        if !m.layer.ha.cm || !m.layer.hm.cm {
            return Err(format!(
                "{ENV_W6H_DECODE}=1: MTP layer missing MMA8 HC2 weights"
            ));
        }
        if m.layer.stq_pe.is_some() {
            if !m.layer.rtr.as_ref().is_some_and(|r| r.bits == 16) {
                return Err(format!(
                    "{ENV_W6H_DECODE}=1: STQ MTP layer requires 16-bit router"
                ));
            }
            let mtp_sh_ok = match m.layer.stq_shx {
                Some(sh) => {
                    sh.gate.rate_n == 96
                        && sh.up.rate_n == 96
                        && sh.down.rate_n == 96
                        && sh.gate.n == cfg.sh_inter
                        && sh.up.n == cfg.sh_inter
                }
                None => !m.layer.sdn.fr && m.layer.sdn.bits == 8 && m.layer.sdn.gs == 128,
            };
            if !mtp_sh_ok {
                return Err(format!(
                    "{ENV_W6H_DECODE}=1: STQ MTP layer requires STQ (K6) or 8-bit gs=128 affine shared down weights"
                ));
            }
        }
    }
    let mtp_ly = mtp.map(|m| &m.layer);
    for (idx, ly) in model.layers.iter().chain(mtp_ly).enumerate() {
        if let Some(p) = ly.ple.as_ref().filter(|p| p.stq_kv.is_none()) {
            let kv = &p.kv;
            if !kv.fr && kv.bits == 8 && kv.gs == 64 {
                ple_kv_bounds(kv.n, kv.k, (kv.q, kv.sb), ly.a.length())
                    .map_err(|e| format!("{ENV_W6H_DECODE}=1: layer {idx}: {e}"))?;
            }
        }
    }
    Ok(())
}

/// Pure late-binding resolution for `ERALLM_METAL_WAVE6_DECODE`:
/// - `Tri::Off`: skips eligibility and pipeline build, returning `Ok(None)`.
/// - `Tri::On`: fails closed with `RuntimeError::Config` on eligibility failure and `RuntimeError::Runtime` on
///   hardware / pipeline build failure.
/// - `Tri::Auto`: falls back cleanly to `Ok(None)` and calls `clear_w3()` on either eligibility failure or
///   hardware / pipeline build failure (e.g. insufficient device threadgroup capacity).
pub fn resolve_bind_outcome<T>(
    mode: Tri,
    elig: std::result::Result<(), String>,
    build: impl FnOnce() -> std::result::Result<T, String>,
    clear_w3: impl FnOnce(),
) -> Result<Option<T>> {
    match mode {
        Tri::Off => Ok(None),
        Tri::On => {
            elig.map_err(RuntimeError::Config)?;
            build().map(Some).map_err(RuntimeError::Runtime)
        }
        Tri::Auto => {
            if elig.is_err() {
                clear_w3();
                return Ok(None);
            }
            match build() {
                Ok(v) => Ok(Some(v)),
                Err(_) => {
                    clear_w3();
                    Ok(None)
                }
            }
        }
    }
}

/// Open-time binding & validation (runs before `promote_ready` / lease acquisition).
/// Compiles `wave6h_decode.metal` and attaches `model.s.w6h` when `w6h.decode` is active (`w6h.mma` selects the MMA8
/// K6 kernels); under `Tri::Auto`, unmet runtime/layer prerequisites or hardware limits fall back cleanly and clear
/// `w3cfg.w6h`.
#[cfg(target_os = "macos")]
pub fn bind(
    w6h: Wave6hCfg,
    model: &mut crate::run::Model,
    mtp: Option<&crate::mtp::Mtp>,
) -> Result<()> {
    let w3 = model.s.w3cfg;
    match w6h.decode {
        Tri::Off => {
            if w3.w6h {
                return Err(RuntimeError::Config(format!(
                    "{ENV_W6H_DECODE}: Wave 3 QSA W6H plumbing mismatch (w3={w3:?}, w6h={w6h:?})"
                )));
            }
            return Ok(());
        }
        Tri::On => {
            if w3.w6h != w3.decode_split {
                return Err(RuntimeError::Config(format!(
                    "{ENV_W6H_DECODE}: Wave 3 QSA W6H plumbing mismatch (w3={w3:?}, w6h={w6h:?})"
                )));
            }
        }
        Tri::Auto => {
            if w3.w6h && !w3.decode_split {
                return Err(RuntimeError::Config(format!(
                    "{ENV_W6H_DECODE}: Wave 3 QSA W6H plumbing mismatch (w3={w3:?}, w6h={w6h:?})"
                )));
            }
            if w3.decode_split && !w3.w6h {
                return Ok(());
            }
        }
    }
    let cfg = crate::model_cfg::global_cfg();
    let elig = check_bind_eligible(cfg, model, mtp);
    let dev = &model.dev;
    let w3cfg = &mut model.s.w3cfg;
    let built = resolve_bind_outcome(
        w6h.decode,
        elig,
        || crate::eng::W6hScr::try_new(dev, cfg, w6h.mma),
        || w3cfg.w6h = false,
    )?;
    if let Some(scr) = built {
        if let Some(crate::lmf1::Lm::Stq(stq)) = model.lmh.as_mut() {
            if let Err(e) = stq.enable_fast_draft(&model.dev) {
                match w6h.decode {
                    Tri::On => return Err(RuntimeError::Runtime(e)),
                    Tri::Auto => eprintln!("{ENV_W6H_DECODE} auto fast-draft fallback: {e}"),
                    Tri::Off => unreachable!(),
                }
            }
        }
        model.s.w6h = Some(scr);
    }
    Ok(())
}

/// `k_plekv_w6h_m*` shape & weight-buffer gate (pure; open time and dispatch): `n, k > 0`, `n % 64 == 0`,
/// `k % 64 == 0`, 16-byte aligned `q` rows and 4-byte aligned `sb`, and both `[n][k]` u8 weights and `[n][k / 64]`
/// u32 affine words inside the `len`-byte weight buffer.
pub fn ple_kv_bounds(
    n: usize,
    k: usize,
    (q, sb): (u64, u64),
    len: u64,
) -> std::result::Result<(), String> {
    let end = |off: u64, bytes: Option<usize>| bytes.and_then(|b| off.checked_add(b as u64));
    let (qe, sbe) = (
        end(q, n.checked_mul(k)),
        end(sb, n.checked_mul(k / 64).and_then(|v| v.checked_mul(4))),
    );
    if n == 0 || k == 0 || n % 64 != 0 || k % 64 != 0 || q % 16 != 0 || sb % 4 != 0 {
        return Err(format!(
            "PLE kv n={n} k={k} q_off={q} sb_off={sb} unsupported by k_plekv_w6h (need n, k > 0, n % 64 == 0, k % 64 == 0, q_off % 16 == 0, sb_off % 4 == 0)"
        ));
    }
    if !qe.is_some_and(|e| e <= len) || !sbe.is_some_and(|e| e <= len) {
        return Err(format!(
            "PLE kv n={n} k={k} q_off={q} sb_off={sb} exceeds the {len}-byte weight buffer"
        ));
    }
    Ok(())
}
