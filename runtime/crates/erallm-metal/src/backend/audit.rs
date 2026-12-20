//! Strictly 0-GPU offline Metal shader library export for CI compilation & SHA-256 bit-identity audit.

use std::path::{Path, PathBuf};

use erallm_runtime::{Result, RuntimeError};

/// Metadata for one dumped `.metal` shader library produced by [`dump_msl_for_audit`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DumpedMslFile {
    /// File name (e.g. `"main.metal"`, `"stq.metal"`).
    pub name: String,
    /// Full output path written on disk.
    pub path: PathBuf,
    /// Payload size in bytes.
    pub bytes: usize,
}

/// Strictly 0-GPU offline export of the parameterized `stq.metal` shader source for `arch`.
pub fn dump_stq_msl_for_audit(arch: &str) -> Result<String> {
    #[cfg(target_os = "macos")]
    {
        let mcfg =
            crate::model_cfg::ModelCfg::from_arch_flag(arch).map_err(RuntimeError::Config)?;
        let mut src = crate::stq_kern::stq_msl_for(&mcfg);
        if let Ok(v) = std::env::var("Q38_DUMP_GEMV") {
            for c in v.split(',').filter(|c| !c.is_empty()) {
                let parts: Vec<usize> = c
                    .split(':')
                    .map(|t| {
                        t.parse::<usize>().map_err(|_| {
                            RuntimeError::InvalidInput(format!("invalid Q38_DUMP_GEMV entry '{c}'"))
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                if parts.len() != 3 {
                    return Err(RuntimeError::InvalidInput(format!(
                        "Q38_DUMP_GEMV entry '{c}' must have 3 colon-separated integers"
                    )));
                }
                src += &crate::stq_kern::k6_gemv_msl(
                    &format!("k_pg_m{}_s{}_t{}", parts[0], parts[1], parts[2]),
                    parts[0],
                    parts[1],
                    parts[2],
                );
            }
        }
        Ok(src)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = arch;
        Err(RuntimeError::BackendUnavailable {
            backend: "metal".into(),
            reason: "offline Metal MSL codegen is only available on macOS".into(),
        })
    }
}

#[cfg(target_os = "macos")]
fn collect_audit_msl_libs(
    mcfg: crate::model_cfg::ModelCfg,
    topk: usize,
) -> Vec<(&'static str, String)> {
    let gdnw_src = crate::gdnw::gdn_weyl_msl(
        mcfg.gdn_kh,
        mcfg.gdn_vh,
        mcfg.gdn_kd,
        mcfg.gdn_vd_head,
        mcfg.eps,
    ) + &crate::gdnw::gdn_m3_msl(4)
        + &crate::gdnw::gdn_m3dc_msl(4)
        + &crate::gdnw::gdn_mxdc_all(4, crate::eng::MMAX)
        + &crate::gdnw::gdn_m1dc_msl(4)
        + &crate::gdnw::gdn_m2bz_msl(4)
        + &crate::gdnw::gdn_prefill_m32_msl();

    let mut libs: Vec<(&'static str, String)> = vec![
        ("main.metal", crate::eng::library_src()),
        (
            "hc2.metal",
            crate::hc2::msl_for(mcfg.d, mcfg.hc_lr, mcfg.eps),
        ),
        (
            "hc2_mma8.metal",
            crate::hc2m16::msl_mma8_for(mcfg.d, mcfg.hc_lr, mcfg.eps),
        ),
        (
            "hc2_mma16.metal",
            crate::hc2m16::msl_for(mcfg.d, mcfg.hc_lr, mcfg.eps),
        ),
        ("gdnw.metal", gdnw_src),
        (
            "lmf1.metal",
            crate::lmf1::lmh_frt1_msl_for(mcfg.d, mcfg.vocab),
        ),
        ("stq.metal", crate::stq_kern::stq_msl_for(&mcfg)),
        (
            "wave3_qsa.metal",
            crate::qsa::wave3_msl::wave3_library_src(&mcfg, topk, true),
        ),
        (
            "wave4_k6_m6.metal",
            crate::stq_kern::wave4_k6_library_src(&mcfg),
        ),
        ("wave4_mtp.metal", crate::wave4::wave4_mtp_msl()),
        (
            "wave6h_decode.metal",
            crate::stq_kern::wave6h_cfg::library(&mcfg),
        ),
        ("wave6a.metal", crate::stq_kern::wave6a_library_src(&mcfg)),
        (
            "wave6d_smat.metal",
            crate::stq_kern::wave6d_smat_library_src(&mcfg),
        ),
        // Recipe B raw BF16 dense projections (`CODEC_RAW` trunk / rest_nonexp), always compiled by `Kern::new`.
        ("bf16d.metal", crate::eng::bf16d::bf16d_msl()),
    ];
    if crate::qsa::wave3_msl::w6h_qsa_validate(&mcfg).is_ok() {
        // Wave 6L-2: the exact `Kern::bind_wave3` assembly under `ERALLM_METAL_WAVE6_DECODE=1` (with `_kb` copies).
        libs.push((
            "wave3_w6h_qsa.metal",
            crate::qsa::wave3_msl::wave3_complete_library_src(&mcfg, topk, true, true),
        ));
    }
    if crate::hc2m16::wave6_hc::validate_shape(mcfg.d, mcfg.hc_lr, mcfg.hc).is_ok() {
        libs.push((
            "wave6_hc.metal",
            crate::hc2m16::wave6_hc::msl_for(mcfg.d, mcfg.hc_lr, mcfg.eps),
        ));
    }
    let w6e_shape = (mcfg.qsa_qh, mcfg.qsa_kvh, mcfg.qsa_hd, mcfg.qsa_rot);
    if crate::qsa::wave6e::validate_shape(w6e_shape, crate::eng::tmax(), topk).is_ok() {
        libs.push((
            "wave6e_qsa.metal",
            crate::qsa::wave6e_msl::wave6e_library_src(&mcfg, topk, true),
        ));
    }
    if crate::gdn_wy::validate_shape(&mcfg).is_ok() {
        libs.push((
            "wave6g_gdn_wy.metal",
            crate::gdn_wy::wave6g_gdn_wy_library_src(&mcfg),
        ));
    }
    if crate::mps_pf::validate_shape(&mcfg).is_ok() {
        libs.push((
            "wave6i_mps_pf.metal",
            crate::mps_pf::wave6i_mps_pf_library_src(&mcfg),
        ));
    }
    if let Ok(Some(req)) = crate::probit::ProbitRequest::parse(
        &std::collections::BTreeMap::from([
            (crate::probit::KEY_SIGMA.to_string(), "1.0".to_string()),
            (crate::probit::KEY_TAU.to_string(), "2.0".to_string()),
            (crate::probit::KEY_MODE.to_string(), "cheap".to_string()),
            (crate::probit::KEY_TAPER_LO.to_string(), "1.0".to_string()),
        ]),
        |_| None,
    ) {
        if let Ok(pcfg) = mcfg.clone().with_probit(&req) {
            libs.push((
                "probit_cheap_taper_stq.metal",
                crate::stq_kern::stq_msl_for(&pcfg),
            ));
            libs.push((
                "probit_cheap_taper_w6h.metal",
                crate::stq_kern::wave6h_cfg::library(&pcfg),
            ));
        }
    }
    if mcfg.is_125b_legacy() {
        libs.push((
            "hc2m.metal",
            crate::hc2::msl_for(mcfg.d, mcfg.hc_lr, mcfg.eps) + &crate::hc2m::msl(crate::eng::MMAX),
        ));
    }
    libs
}

/// Strictly 0-GPU offline export of ALL parameterized Metal shader libraries (`main.metal`,
/// `hc2.metal`, `hc2_mma8.metal`, `hc2_mma16.metal`, `gdnw.metal`, `lmf1.metal`, `stq.metal`,
/// and `hc2m.metal` for `qwen3.8`) byte-for-byte identical to `q38c dump-arch-msl` (`eb9b8ce`), plus the additive
/// opt-in Wave 3 QSA library `wave3_qsa.metal` (with its `_kb` copies) and the additive opt-in Wave 4 libraries
/// `wave4_k6_m6.metal` (`ERALLM_METAL_K6_M6`) and `wave4_mtp.metal` (`ERALLM_METAL_MTP_MAX_DRAFTS > 2`), and the
/// additive opt-in Wave 6A library `wave6a.metal` (`ERALLM_METAL_WAVE6_PF_MOE2048` / `ERALLM_METAL_WAVE6_DENSE_SMEM`),
/// and the additive opt-in Wave 6C library `wave6_hc.metal` (`ERALLM_METAL_WAVE6_HC_PF`, Wave 6C-supported shapes)
/// and Wave 6D library `wave6d_smat.metal` (`ERALLM_METAL_WAVE6_{K6,MOE}_SMAT`), the Wave 6E-1 library
/// `wave6e_qsa.metal` (`ERALLM_METAL_WAVE6_QSA_MASKED`, with its `_kb` attention copy), Wave 6G-1
/// `wave6g_gdn_wy.metal` (`ERALLM_METAL_WAVE6_GDN_WY`), Wave 6H `wave6h_decode.metal`
/// (`ERALLM_METAL_WAVE6_DECODE`) with the Wave 6L-2 QSA library `wave3_w6h_qsa.metal` (Wave 3 + W6H kernels and
/// `_kb` copies), Wave 6I-1 `wave6i_mps_pf.metal` (`ERALLM_METAL_WAVE6_MPS_PF`), the opt-in probit
/// cheap+C1-taper libraries `probit_cheap_taper_{stq,w6h}.metal` (when architecture supports probit),
/// and the always-compiled raw BF16 dense library `bf16d.metal` (Recipe B `CODEC_RAW` projections).
pub fn dump_msl_for_audit(arch: &str, out_dir: &Path) -> Result<Vec<DumpedMslFile>> {
    #[cfg(target_os = "macos")]
    {
        std::fs::create_dir_all(out_dir)?;
        let mcfg =
            crate::model_cfg::ModelCfg::from_arch_flag(arch).map_err(RuntimeError::Config)?;
        // R1-M1 + R3-M1 + R6-M1: validate `Q38_QSA_TOPK`, `Q38_QSA_G`, and `Q38_KPROF_QSAG` (including model GQA
        // divisibility) fallibly before taking `METAL_OPEN_LOCK`, WITHOUT initializing `TOPK`/`QG` caches until
        // overlay guards inside `run_locked_msl_audit_export` have passed.
        let _ = crate::qsa::cached_or_parse_topk(std::env::var(crate::qsa::ENV_QSA_TOPK))
            .map_err(RuntimeError::Config)?;
        let _ = crate::qsa::try_qsa_kvput_available(
            &|k| std::env::var(k),
            crate::qsa::cached_qsa_g(),
            Some((mcfg.qsa_qh, mcfg.qsa_kvh)),
        )
        .map_err(RuntimeError::Config)?;
        super::step_support::run_locked_msl_audit_export(|| {
            let topk = crate::qsa::try_topk().map_err(RuntimeError::Config)?;
            crate::model_cfg::init_global_cfg(mcfg.clone());
            crate::eng::ne_init(mcfg.ne);
            crate::eng::set_rope_cfg(mcfg.rope.clone());
            let libs = collect_audit_msl_libs(mcfg, topk);
            let mut dumped = Vec::with_capacity(libs.len());
            for (name, src) in libs {
                let path = out_dir.join(name);
                std::fs::write(&path, &src)?;
                dumped.push(DumpedMslFile {
                    name: name.to_string(),
                    path,
                    bytes: src.len(),
                });
            }
            Ok(dumped)
        })
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (arch, out_dir);
        Err(RuntimeError::BackendUnavailable {
            backend: "metal".into(),
            reason: "offline Metal MSL codegen is only available on macOS".into(),
        })
    }
}
