//! Recipe B open guard: checkpoints with zero-centred RMSNorm weights (`norm_convention = "zero_centred"`) and / or
//! `CODEC_RAW` BF16 dense trunk / rest_nonexp matrices run only on the default kernel paths. Every opt-in kernel path
//! that reads folded `bf16(1 + w)` gammas or STQ / affine-8 weights directly is rejected at open, before any load.
//!
//! Each opt-in is parsed by the exact reader its dispatch uses (no second parser that could disagree):
//! `Q38_MEGA` by [`crate::run::mega_flag`] (any value but `"0"` is on, so `Q38_MEGA=false` is on), the Wave 6A / 6D
//! dense toggles by [`crate::wave2::Wave6aCfg::from_var_lookup`] over the open's pinned env, and the Wave 6B / 6C /
//! 6H / 6I toggles from the open-validated [`Wave6bEnvCfg`].

use erallm_runtime::{Result, RuntimeError};

use super::spec_runtime::{Tri, Wave6bEnvCfg};

/// Opt-in kernel paths of one open that Recipe B checkpoints cannot run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct KernelOptIns {
    /// `Q38_MEGA`: GDN megakernel (folded gammas, affine-8 weights).
    pub mega: bool,
    /// `ERALLM_METAL_WAVE6_DECODE`: Wave 6H decode (STQ / chunk-major HC2 weights, folded gammas).
    pub w6_decode: bool,
    /// `ERALLM_METAL_PREFILL_MOE_HALF`: Wave 2 FP16 MoE prefill (STQ trunk / MoE).
    pub w2_moe_half: bool,
    /// `ERALLM_METAL_WAVE6_PF_MOE2048`: Wave 6A whole-chunk MoE prefill (STQ MoE).
    pub w6_pf_moe2048: bool,
    /// `ERALLM_METAL_WAVE6_MOE_SMAT`: Wave 6D MoE SMAT prefill (STQ MoE).
    pub w6_moe_smat: bool,
    /// `ERALLM_METAL_WAVE6_HC_PF`: Wave 6C HC4 prefill (chunk-major HC2 weights, folded gammas).
    pub w6_hc_pf: bool,
    /// `ERALLM_METAL_WAVE6_MPS_PF`: Wave 6I HC2 / K6 prefill (affine-8 HC, STQ trunk).
    pub w6_mps_pf: bool,
    /// `ERALLM_METAL_WAVE6_GDN_WY`: Wave 6G chunked WY GDN prefill (STQ / folded gammas).
    pub w6_gdn_wy: bool,
    /// `ERALLM_METAL_WAVE6_QSA_MASKED`: Wave 6E block-masked QSA prefill (STQ / folded gammas).
    pub w6_qsa_masked: bool,
    /// `ERALLM_METAL_WAVE6_K6_SMAT`: Wave 6D dense K6 SMAT prefill (STQ trunk only).
    pub w6_k6_smat: bool,
    /// `ERALLM_METAL_WAVE6_DENSE_SMEM`: Wave 6A TG-staged unpack-once K6 GEMM (STQ trunk only).
    pub w6_dense_smem: bool,
}

impl KernelOptIns {
    /// `get`: the open's env lookup pinned to the preflight Wave 6D values (`wave6d_cfg::pinned_env`);
    /// `w6b`: the open-validated Wave 6B toggles.
    pub(crate) fn from_open(
        get: impl Fn(&str) -> std::result::Result<String, std::env::VarError>,
        w6b: &Wave6bEnvCfg,
    ) -> Result<Self> {
        let w6a = crate::wave2::Wave6aCfg::from_var_lookup(&get).map_err(RuntimeError::Config)?;
        Ok(Self {
            mega: crate::run::mega_flag(get(crate::wave2::ENV_MEGA)),
            // Only explicit `=1` (`Tri::On`) fails closed on Recipe B; `Auto` falls back cleanly.
            w6_decode: w6b.decode == Tri::On,
            w2_moe_half: w6b.moe_half == Tri::On,
            w6_pf_moe2048: w6b.pf_moe2048 == Tri::On,
            w6_moe_smat: w6b.moe_smat == Tri::On,
            w6_hc_pf: w6b.hc_pf == Tri::On,
            w6_mps_pf: w6b.mps_pf == Tri::On,
            w6_gdn_wy: w6b.gdn_wy == Tri::On,
            w6_qsa_masked: w6b.qsa_masked == Tri::On,
            w6_k6_smat: w6a.w6d.k6_smat,
            w6_dense_smem: w6a.dense_smem,
        })
    }

    fn active(&self) -> Vec<&'static str> {
        [
            (self.mega, crate::wave2::ENV_MEGA),
            (self.w6_decode, "ERALLM_METAL_WAVE6_DECODE"),
            (self.w2_moe_half, crate::wave2::ENV_MOE_HALF),
            (self.w6_pf_moe2048, crate::wave2::ENV_W6_PF_MOE2048),
            (
                self.w6_moe_smat,
                crate::stq_kern::wave6d_cfg::ENV_W6D_MOE_SMAT,
            ),
            (self.w6_hc_pf, "ERALLM_METAL_WAVE6_HC_PF"),
            (self.w6_mps_pf, crate::mps_pf::ENV_WAVE6_MPS_PF),
            (self.w6_gdn_wy, crate::gdn_wy::ENV_W6G_GDN_WY),
            (self.w6_qsa_masked, crate::qsa::wave6e::ENV_W6E_QSA_MASKED),
            (
                self.w6_k6_smat,
                crate::stq_kern::wave6d_cfg::ENV_W6D_K6_SMAT,
            ),
            (self.w6_dense_smem, crate::wave2::ENV_W6_DENSE_SMEM),
        ]
        .into_iter()
        .filter_map(|(on, name)| on.then_some(name))
        .collect()
    }
}

/// Rejects every active opt-in of `req` when the checkpoint is Recipe B (`zero_centred` or `raw_dense`).
pub(crate) fn validate_recipe_b_kernels(
    zero_centred: bool,
    raw_dense: bool,
    req: &KernelOptIns,
) -> Result<()> {
    if !zero_centred && !raw_dense {
        return Ok(());
    }
    let on = req.active();
    if on.is_empty() {
        return Ok(());
    }
    Err(RuntimeError::Config(format!(
        "{} unsupported for checkpoints with zero-centred RMSNorm weights (zero_centred={zero_centred}) or raw BF16 \
         dense matrices (raw_dense={raw_dense}); unset {} (Q38_MEGA: any value but 0 enables it)",
        on.join(", "),
        if on.len() == 1 { "it" } else { "them" }
    )))
}

/// Store keys of `CODEC_RAW` BF16 dense matrices in the Recipe B trunk / rest_nonexp families.
pub(crate) fn is_recipe_b_raw_dense_key(key: &str, dtype: &str, rank: usize) -> bool {
    const SUFFIXES: [&str; 19] = [
        "input_mix_weight_down.weight",
        "input_mix_weight_up.weight",
        "linear_attn.in_proj_a.weight",
        "linear_attn.in_proj_b.weight",
        "ple.key_proj.weight",
        "ple.value_proj.weight",
        "linear_attn.in_proj_qkv.weight",
        "linear_attn.in_proj_z.weight",
        "linear_attn.out_proj.weight",
        "self_attn.q_proj.weight",
        "self_attn.k_proj.weight",
        "self_attn.v_proj.weight",
        "self_attn.o_proj.weight",
        "self_attn.indexer.index_qk_proj.weight",
        "mlp.shared_expert.gate_proj.weight",
        "mlp.shared_expert.up_proj.weight",
        "mlp.shared_expert.down_proj.weight",
        "mtp.fc_hidden.weight",
        "mtp.fc_embedding.weight",
    ];
    dtype == "BF16" && rank == 2 && SUFFIXES.iter().any(|s| key.ends_with(s))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env::VarError;

    fn lookup(
        pairs: &'static [(&'static str, &'static str)],
    ) -> impl Fn(&str) -> std::result::Result<String, VarError> {
        move |k: &str| {
            pairs
                .iter()
                .find(|(n, _)| *n == k)
                .map(|(_, v)| v.to_string())
                .ok_or(VarError::NotPresent)
        }
    }
    fn req(pairs: &'static [(&'static str, &'static str)]) -> KernelOptIns {
        KernelOptIns::from_open(lookup(pairs), &Wave6bEnvCfg::default()).unwrap()
    }

    #[test]
    fn q38_mega_guard_uses_the_dispatch_parser() {
        // `Q38_MEGA=false` / `off` / `""` enable the megakernel at dispatch, so the guard must see them as on.
        for v in ["1", "false", "off", "no", "", " 0"] {
            assert!(crate::run::mega_flag(Ok(v.to_string())), "{v:?}");
        }
        assert!(!crate::run::mega_flag(Ok("0".into())));
        assert!(!crate::run::mega_flag(Err(VarError::NotPresent)));
        assert!(req(&[("Q38_MEGA", "false")]).mega);
        assert!(req(&[("Q38_MEGA", "1")]).mega);
        assert!(!req(&[("Q38_MEGA", "0")]).mega);
        assert!(!req(&[]).mega);
        for r in [req(&[("Q38_MEGA", "false")]), req(&[("Q38_MEGA", "1")])] {
            let e = validate_recipe_b_kernels(true, false, &r)
                .unwrap_err()
                .to_string();
            assert!(e.contains("Q38_MEGA"), "{e}");
            assert!(validate_recipe_b_kernels(false, true, &r).is_err());
            // legacy plus-one / STQ checkpoints keep every opt-in
            assert!(validate_recipe_b_kernels(false, false, &r).is_ok());
        }
        assert!(validate_recipe_b_kernels(true, true, &req(&[("Q38_MEGA", "0")])).is_ok());
    }

    #[test]
    fn wave6_dense_opt_ins_rejected_for_recipe_b() {
        for (k, field) in [
            ("ERALLM_METAL_WAVE6_K6_SMAT", 0),
            ("ERALLM_METAL_WAVE6_DENSE_SMEM", 1),
        ] {
            let on: &'static [(&'static str, &'static str)] = match field {
                0 => &[("ERALLM_METAL_WAVE6_K6_SMAT", "1")],
                _ => &[("ERALLM_METAL_WAVE6_DENSE_SMEM", "1")],
            };
            let r = req(on);
            assert_eq!((r.w6_k6_smat, r.w6_dense_smem), (field == 0, field == 1));
            let e = validate_recipe_b_kernels(false, true, &r)
                .unwrap_err()
                .to_string();
            assert!(e.contains(k), "{e}");
            assert!(validate_recipe_b_kernels(true, false, &r).is_err());
            assert!(validate_recipe_b_kernels(false, false, &r).is_ok());
        }
        // explicit off values parse as off (strict Wave 6A / 6D parser); malformed values are config errors
        let off = req(&[
            ("ERALLM_METAL_WAVE6_K6_SMAT", "0"),
            ("ERALLM_METAL_WAVE6_DENSE_SMEM", ""),
        ]);
        assert_eq!(off, KernelOptIns::default());
        assert!(validate_recipe_b_kernels(true, true, &off).is_ok());
        assert!(KernelOptIns::from_open(
            lookup(&[("ERALLM_METAL_WAVE6_K6_SMAT", "true")]),
            &Wave6bEnvCfg::default()
        )
        .is_err());
    }

    #[test]
    fn wave6b_opt_ins_come_from_the_validated_open_cfg() {
        // Default `Tri::Auto` for decode / HC / MPS prefill must not fail closed on Recipe B.
        let auto_r = KernelOptIns::from_open(lookup(&[]), &Wave6bEnvCfg::default()).unwrap();
        assert!(!auto_r.w6_decode && !auto_r.w6_hc_pf && !auto_r.w6_mps_pf);
        assert!(validate_recipe_b_kernels(true, true, &auto_r).is_ok());

        let w6b = Wave6bEnvCfg {
            decode: Tri::On,
            hc_pf: Tri::On,
            mps_pf: Tri::On,
            ..Wave6bEnvCfg::default()
        };
        let r = KernelOptIns::from_open(lookup(&[]), &w6b).unwrap();
        let e = validate_recipe_b_kernels(true, true, &r)
            .unwrap_err()
            .to_string();
        for k in [
            "ERALLM_METAL_WAVE6_DECODE",
            "ERALLM_METAL_WAVE6_HC_PF",
            "ERALLM_METAL_WAVE6_MPS_PF",
        ] {
            assert!(e.contains(k), "{k}: {e}");
        }
        assert!(validate_recipe_b_kernels(false, false, &r).is_ok());
    }

    #[test]
    fn recipe_b_raw_dense_keys() {
        assert!(is_recipe_b_raw_dense_key(
            "language_model.model.layers.3.linear_attn.in_proj_qkv.weight",
            "BF16",
            2
        ));
        assert!(is_recipe_b_raw_dense_key(
            "language_model.model.hyper_connection_mixer.input_mix_weight_down.weight",
            "BF16",
            2
        ));
        assert!(is_recipe_b_raw_dense_key(
            "language_model.mtp.fc_hidden.weight",
            "BF16",
            2
        ));
        assert!(is_recipe_b_raw_dense_key(
            "language_model.mtp.fc_embedding.weight",
            "BF16",
            2
        ));
        // affine (U32 packed) and norm vectors are not raw dense matrices
        assert!(!is_recipe_b_raw_dense_key(
            "language_model.model.layers.3.linear_attn.in_proj_qkv.weight",
            "U32",
            2
        ));
        assert!(!is_recipe_b_raw_dense_key(
            "language_model.model.layers.3.attn_hyper_connection.hc_norm.weight",
            "BF16",
            1
        ));
    }

    #[test]
    fn recipe_b_rejects_all_seven_promoted_prefill_toggles_when_explicit_on_and_allows_auto() {
        let mut all_auto = Wave6bEnvCfg::default();
        all_auto.sync_prefill(crate::backend::prefill_auto::PrefillTri::default());
        let auto_req = KernelOptIns::from_open(lookup(&[]), &all_auto).unwrap();
        assert!(validate_recipe_b_kernels(true, false, &auto_req).is_ok());
        assert!(validate_recipe_b_kernels(false, true, &auto_req).is_ok());

        type Setter = fn(&mut Wave6bEnvCfg, Tri);
        let cases: &[(&str, Setter)] = &[
            (crate::wave2::ENV_MOE_HALF, |c, t| c.moe_half = t),
            (crate::wave2::ENV_W6_PF_MOE2048, |c, t| c.pf_moe2048 = t),
            (crate::stq_kern::wave6d_cfg::ENV_W6D_MOE_SMAT, |c, t| {
                c.moe_smat = t
            }),
            ("ERALLM_METAL_WAVE6_HC_PF", |c, t| c.hc_pf = t),
            (crate::mps_pf::ENV_WAVE6_MPS_PF, |c, t| c.mps_pf = t),
            (crate::gdn_wy::ENV_W6G_GDN_WY, |c, t| c.gdn_wy = t),
            (crate::qsa::wave6e::ENV_W6E_QSA_MASKED, |c, t| {
                c.qsa_masked = t
            }),
        ];
        for &(name, set) in cases {
            let mut cfg = Wave6bEnvCfg::default();
            set(&mut cfg, Tri::On);
            let req = KernelOptIns::from_open(lookup(&[]), &cfg).unwrap();
            for (zc, rd) in [(true, false), (false, true)] {
                let err = validate_recipe_b_kernels(zc, rd, &req)
                    .unwrap_err()
                    .to_string();
                assert!(err.contains(name), "{name} (zc={zc}, rd={rd}): {err}");
            }
            assert!(validate_recipe_b_kernels(false, false, &req).is_ok());
        }
    }
}
