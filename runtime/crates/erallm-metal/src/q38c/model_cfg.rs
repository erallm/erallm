//! Dual-architecture model configuration (`Qwen3.8-Flash-Next` 125B `qwen4_exp` & `Qwen4-35B-A3B` 35B `qwen4_moe`).
//!
//! Single source of truth for all runtime dimensions, strides, grid counts, and MSL compile-time constants.
//! Every derived invariant (`D % 128 == 0`, `I % 128 == 0`, `HC_LR % 64 == 0`, `HV % HK == 0`, `NQ % NKV == 0`)
//! is strictly validated on load so out-of-bounds kernels or silent shape conflations fail loudly before any GPU call.

use std::path::Path;
use std::sync::OnceLock;

use crate::stq::RopeConfig;

#[derive(Clone, Debug, PartialEq)]
pub struct ModelCfg {
    pub model_type: String,
    pub nl: usize,
    pub d: usize,
    pub hc: usize,
    pub hc_lr: usize,
    pub ne: usize,
    pub topk: usize,
    pub inter: usize,
    pub sh_inter: usize,
    pub gdn_kh: usize,
    pub gdn_vh: usize,
    pub gdn_kd: usize,
    pub gdn_vd_head: usize,
    pub gdn_conv_k: usize,
    pub qsa_qh: usize,
    pub qsa_kvh: usize,
    pub qsa_hd: usize,
    pub qsa_rot: usize,
    pub full_attn_interval: usize,
    pub idx_nh: usize,
    pub idx_kvh: usize,
    pub idx_hd: usize,
    pub idx_cr: usize,
    pub idx_budget: usize,
    pub ple_dim: usize,
    pub ple_heads: usize,
    pub ple_head_dim: usize,
    pub ple_conv_k: usize,
    pub ple_layer_ids: Vec<usize>,
    pub vocab: usize,
    pub eps: f32,
    pub max_pos: usize,
    pub rope: RopeConfig,
}

impl ModelCfg {
    /// Default verified `Qwen3.8-Flash-Next` (125B, `qwen4_exp`, `48L/2560/512/k10/640`).
    pub fn qwen38_125b() -> Self {
        Self {
            model_type: "qwen4_exp".to_string(),
            nl: 48,
            d: 2560,
            hc: 4,
            hc_lr: 320,
            ne: 512,
            topk: 10,
            inter: 640,
            sh_inter: 640,
            gdn_kh: 16,
            gdn_vh: 48,
            gdn_kd: 128,
            gdn_vd_head: 128,
            gdn_conv_k: 4,
            qsa_qh: 24,
            qsa_kvh: 2,
            qsa_hd: 256,
            qsa_rot: 64,
            full_attn_interval: 4,
            idx_nh: 4,
            idx_kvh: 1,
            idx_hd: 128,
            idx_cr: 4,
            idx_budget: 2048,
            ple_dim: 2560,
            ple_heads: 16,
            ple_head_dim: 160,
            ple_conv_k: 4,
            ple_layer_ids: vec![2],
            vocab: 248_320,
            eps: 1e-6,
            max_pos: 1_048_576,
            rope: RopeConfig::default_qwen4(),
        }
    }

    /// Verified `Qwen4-35B-A3B` (`qwen4_moe`, `40L/2048/256/k8/512`, native 1M default RoPE, 1L MTP).
    pub fn qwen4_35b() -> Self {
        Self {
            model_type: "qwen4_moe".to_string(),
            nl: 40,
            d: 2048,
            hc: 4,
            hc_lr: 256,
            ne: 256,
            topk: 8,
            inter: 512,
            sh_inter: 512,
            gdn_kh: 16,
            gdn_vh: 32,
            gdn_kd: 128,
            gdn_vd_head: 128,
            gdn_conv_k: 4,
            qsa_qh: 16,
            qsa_kvh: 2,
            qsa_hd: 256,
            qsa_rot: 64,
            full_attn_interval: 4,
            idx_nh: 4,
            idx_kvh: 1,
            idx_hd: 128,
            idx_cr: 4,
            idx_budget: 2048,
            ple_dim: 2048,
            ple_heads: 16,
            ple_head_dim: 128,
            ple_conv_k: 4,
            ple_layer_ids: vec![2],
            vocab: 248_320,
            eps: 1e-6,
            max_pos: 1_048_576,
            rope: RopeConfig::default_qwen4(),
        }
    }

    /// Select built-in architecture preset from CLI `--arch` flag (`dump-stq-msl`).
    pub fn from_arch_flag(flag: &str) -> Result<Self, String> {
        match flag.trim().to_ascii_lowercase().as_str() {
            "qwen3.8" | "qwen38" | "qwen3.8-125b" | "125b" | "qwen4_exp" | "qwen4-exp" => {
                Ok(Self::qwen38_125b())
            }
            "qwen4-35b" | "qwen4_35b" | "q4-35b" | "q4_35b" | "35b" | "qwen4_moe" | "qwen4-moe" => {
                Ok(Self::qwen4_35b())
            }
            other => Err(format!(
                "unknown --arch '{other}' (expected 'qwen3.8' or 'qwen4-35b')"
            )),
        }
    }

    /// Parse `ModelCfg` from a runtime checkpoint document (with `text_config`) or `text_config` directly.
    pub fn from_topology_json(cfg: &serde_json::Value) -> Result<Self, String> {
        let tc = cfg.get("text_config").unwrap_or(cfg);
        let top_mt = cfg.get("model_type").and_then(|v| v.as_str()).unwrap_or("");
        let txt_mt = tc
            .get("model_type")
            .and_then(|v| v.as_str())
            .unwrap_or(top_mt);
        let model_type = if !top_mt.is_empty() {
            top_mt.to_string()
        } else if !txt_mt.is_empty() {
            txt_mt.to_string()
        } else {
            "qwen4_exp".to_string()
        };

        // Pick sensible defaults by model_type when optional fields are omitted in minimal test configs.
        let base = if model_type.contains("qwen4_moe") || txt_mt.contains("qwen4_moe") {
            Self::qwen4_35b()
        } else if model_type.is_empty()
            || model_type.contains("qwen4_exp")
            || txt_mt.contains("qwen4_exp")
        {
            Self::qwen38_125b()
        } else {
            return Err(format!(
                "unsupported model_type '{model_type}' (text_config='{txt_mt}'; expected qwen4_exp or qwen4_moe)"
            ));
        };

        let u = |key: &str, def: usize| -> Result<usize, String> {
            match tc.get(key) {
                None | Some(serde_json::Value::Null) => Ok(def),
                Some(v) => v.as_u64().map(|x| x as usize).ok_or_else(|| {
                    format!("architecture.topology.{key} is not a non-negative integer")
                }),
            }
        };

        let nl = u("num_hidden_layers", base.nl)?;
        let d = u("hidden_size", base.d)?;
        let hc = u("hc_count", base.hc)?;
        let hc_lr = u("hc_lowrank", base.hc_lr)?;
        let ne = u("num_experts", base.ne)?;
        let topk = u("num_experts_per_tok", base.topk)?;
        let inter = u("moe_intermediate_size", base.inter)?;
        let sh_inter = u("shared_expert_intermediate_size", inter)?;
        let gdn_kh = u("linear_num_key_heads", base.gdn_kh)?;
        let gdn_vh = u("linear_num_value_heads", base.gdn_vh)?;
        let gdn_kd = u("linear_key_head_dim", base.gdn_kd)?;
        let gdn_vd_head = u("linear_value_head_dim", base.gdn_vd_head)?;
        let gdn_conv_k = u("linear_conv_kernel_dim", base.gdn_conv_k)?;
        let qsa_qh = u("num_attention_heads", base.qsa_qh)?;
        let qsa_kvh = u("num_key_value_heads", base.qsa_kvh)?;
        let qsa_hd = u("head_dim", base.qsa_hd)?;
        let partial_rot = tc
            .get("partial_rotary_factor")
            .and_then(|v| v.as_f64())
            .or_else(|| {
                tc.get("rope_parameters")
                    .and_then(|r| r.get("partial_rotary_factor"))
                    .and_then(|v| v.as_f64())
            })
            .unwrap_or(0.25);
        let qsa_rot = ((qsa_hd as f64) * partial_rot).round() as usize;
        let full_attn_interval = u("full_attention_interval", base.full_attn_interval)?;
        let idx_nh = u("indexer_n_heads", base.idx_nh)?;
        let idx_kvh = u("indexer_kv_heads", base.idx_kvh)?;
        let idx_hd = u("indexer_head_dim", base.idx_hd)?;
        let idx_cr = u("indexer_compress_ratio", base.idx_cr)?;
        let idx_budget = u("indexer_budget", base.idx_budget)?;
        let ple_dim = u("ple_embed_dim", d)?;
        let ngram_size = u("ngram_size", 3)?;
        let heads_per_ngram = u("heads_per_ngram", 8)?;
        let ple_heads = ngram_size
            .saturating_sub(1)
            .checked_mul(heads_per_ngram)
            .ok_or_else(|| "invalid PLE geometry: ple_heads overflows usize".to_string())?;
        if ple_heads == 0 || ple_dim % ple_heads != 0 {
            return Err(format!(
                "invalid PLE geometry: ple_embed_dim={ple_dim} not divisible by ple_heads={ple_heads} (ngram_size={ngram_size}, heads_per_ngram={heads_per_ngram})"
            ));
        }
        let ple_head_dim = ple_dim / ple_heads;
        let ple_conv_k = u("ple_conv_kernel_size", base.ple_conv_k)?;
        let ple_layer_ids = match tc.get("ple_layer_ids").and_then(|v| v.as_array()) {
            Some(arr) => arr
                .iter()
                .map(|x| {
                    x.as_u64()
                        .ok_or_else(|| "ple_layer_ids entry not u64".to_string())
                        .map(|n| n as usize)
                })
                .collect::<Result<Vec<_>, _>>()?,
            None => base.ple_layer_ids,
        };
        let vocab = u("vocab_size", base.vocab)?;
        let eps = tc
            .get("rms_norm_eps")
            .and_then(|v| v.as_f64())
            .map(|x| x as f32)
            .unwrap_or(base.eps);
        let max_pos = u("max_position_embeddings", base.max_pos)?;
        let rope = RopeConfig::from_topology_json(cfg);

        let out = Self {
            model_type,
            nl,
            d,
            hc,
            hc_lr,
            ne,
            topk,
            inter,
            sh_inter,
            gdn_kh,
            gdn_vh,
            gdn_kd,
            gdn_vd_head,
            gdn_conv_k,
            qsa_qh,
            qsa_kvh,
            qsa_hd,
            qsa_rot,
            full_attn_interval,
            idx_nh,
            idx_kvh,
            idx_hd,
            idx_cr,
            idx_budget,
            ple_dim,
            ple_heads,
            ple_head_dim,
            ple_conv_k,
            ple_layer_ids,
            vocab,
            eps,
            max_pos,
            rope,
        };
        out.validate()?;
        Ok(out)
    }

    #[allow(dead_code)]
    pub fn from_dir(dir: &Path) -> Result<Self, String> {
        let ckpt = erallm_runtime::CheckpointConfig::open(dir)
            .map_err(|e| format!("checkpoint {}: {e}", dir.display()))?;
        Self::from_topology_json(ckpt.document())
    }

    /// Validate every tiling, head-ratio, and kernel invariant up front (checked arithmetic; no usize wrap/panic).
    pub fn validate(&self) -> Result<(), String> {
        let req = |ok: bool, msg: &str| ok.then_some(()).ok_or_else(|| msg.to_string());
        req(self.nl > 0, "num_hidden_layers must be > 0")?;
        req(self.hc == 4, "hc_count unsupported (q38c requires 4)")?;
        req(
            self.d > 0 && self.d % 256 == 0 && self.hc.checked_mul(self.d).is_some(),
            "hidden_size must be a positive multiple of 256 without 4*d overflow",
        )?;
        req(
            self.hc_lr > 0 && self.hc_lr % 64 == 0,
            "hc_lowrank must be a positive multiple of 64",
        )?;
        req(
            self.inter > 0 && self.inter % 128 == 0,
            "moe_intermediate_size must be a positive multiple of 128",
        )?;
        req(
            self.sh_inter > 0 && self.sh_inter % 128 == 0,
            "shared_expert_intermediate_size must be a positive multiple of 128",
        )?;
        req(
            self.ne > 0 && self.ne % 32 == 0 && self.ne <= 512,
            "num_experts must be a positive multiple of 32 and <= 512",
        )?;
        req(
            self.topk > 0
                && self.topk <= self.ne
                && 6 * self.topk <= crate::stq_kern::STQ_MOE_MAX_TASKS
                && 32 * self.topk <= 320,
            "num_experts_per_tok exceeds decode/prefill planner bounds",
        )?;
        req(
            self.gdn_kh > 0 && self.gdn_vh > 0 && self.gdn_vh % self.gdn_kh == 0,
            "GDN heads invalid (vh must be multiple of kh)",
        )?;
        let gvd = self
            .gdn_vh
            .checked_mul(self.gdn_vd_head)
            .filter(|&v| v > 0 && v % 1024 == 0)
            .ok_or("GDN value dim invalid or overflows usize")?;
        req(
            self.gdn_kd > 0
                && self.gdn_kh.checked_mul(self.gdn_kd).is_some()
                && (gvd / 1024).checked_mul(self.d).is_some(),
            "GDN dimensions invalid or overflow usize",
        )?;
        req(
            self.qsa_qh > 0 && self.qsa_kvh > 0 && self.qsa_qh % self.qsa_kvh == 0,
            "QSA heads invalid",
        )?;
        req(
            self.qsa_hd > 0
                && self.qsa_rot > 0
                && self.qsa_rot <= self.qsa_hd
                && self.qsa_rot % 2 == 0,
            "QSA head_dim / rot invalid",
        )?;
        let qout = self
            .qsa_qh
            .checked_mul(self.qsa_hd)
            .filter(|&v| v > 0 && v % 1024 == 0)
            .ok_or("QSA out_dim invalid or overflows usize")?;
        req(
            self.qsa_kvh.checked_mul(self.qsa_hd).is_some()
                && (qout / 1024).checked_mul(self.d).is_some(),
            "QSA dimensions overflow usize",
        )?;
        req(
            self.idx_nh > 0
                && self.idx_hd > 0
                && self
                    .idx_nh
                    .checked_add(self.idx_kvh)
                    .and_then(|h| h.checked_mul(self.idx_hd))
                    .is_some_and(|v| v > 0 && v % 128 == 0),
            "QSA indexer shape invalid or overflows usize",
        )?;
        req(
            self.ple_heads == 16
                && Some(self.ple_dim) == self.ple_heads.checked_mul(self.ple_head_dim)
                && self.ple_head_dim % 32 == 0,
            "PLE geometry invalid",
        )?;
        req(
            self.vocab > 0 && self.vocab % 16 == 0,
            "vocab_size must be a positive multiple of 16",
        )?;
        req(
            self.eps.is_finite() && self.eps > 0.0,
            "rms_norm_eps invalid",
        )
    }

    // ---- Core hidden & Hyper-Connection geometry ----
    #[inline]
    pub fn h(&self) -> usize {
        self.hc * self.d
    }
    #[inline]
    pub fn d_t16(&self) -> usize {
        self.d / 16
    }
    #[inline]
    pub fn i_t16(&self) -> usize {
        self.inter / 16
    }
    #[allow(dead_code)]
    #[inline]
    pub fn sh_i_t16(&self) -> usize {
        self.sh_inter / 16
    }
    #[inline]
    pub fn d_h128(&self) -> usize {
        self.d / 128
    }
    #[inline]
    pub fn i_h128(&self) -> usize {
        self.inter / 128
    }
    #[inline]
    pub fn h_tgs256(&self) -> usize {
        self.h() / 256
    }
    #[inline]
    pub fn d_tgs32(&self) -> usize {
        self.d / 32
    }
    #[inline]
    pub fn hc_nsl(&self) -> usize {
        self.h() / 1024
    }
    #[inline]
    pub fn hc_nd_tgs(&self) -> usize {
        (self.hc_lr / 64) * 16
    }
    #[inline]
    pub fn hc_mo_tgs(&self) -> usize {
        self.d / 32
    }
    #[inline]
    pub fn hc_part_elems(&self) -> usize {
        16 * self.hc_lr
    }
    #[inline]
    pub fn hc_blk_elems(&self) -> usize {
        self.hc * (self.d / 256) * self.hc
    }
    #[inline]
    pub fn h_f4(&self) -> usize {
        self.d / 4
    }

    // ---- MoE geometry ----
    #[allow(dead_code)]
    #[inline]
    pub fn rsh(&self) -> usize {
        self.ne + 2 * self.sh_inter
    }
    #[inline]
    pub fn rtr_tgs(&self) -> usize {
        self.ne / 8
    }
    #[inline]
    pub fn pd_slots(&self) -> usize {
        self.topk + 1
    }
    #[allow(dead_code)]
    #[inline]
    pub fn max_slots(&self, mmax: usize) -> usize {
        mmax * self.topk
    }
    #[inline]
    pub fn sact_tgs(&self) -> usize {
        self.sh_inter.div_ceil(256)
    }

    // ---- GDN geometry ----
    #[inline]
    pub fn gdn_key(&self) -> usize {
        self.gdn_kh * self.gdn_kd
    }
    #[inline]
    pub fn gdn_vd(&self) -> usize {
        self.gdn_vh * self.gdn_vd_head
    }
    #[inline]
    pub fn gdn_ch(&self) -> usize {
        2 * self.gdn_key() + self.gdn_vd()
    }
    #[inline]
    pub fn gdn_proj(&self) -> usize {
        self.gdn_ch() + self.gdn_vd() + 2 * self.gdn_vh
    }
    #[inline]
    pub fn gdn_ft(&self) -> usize {
        self.gdn_key() + self.gdn_vd() + 2 * self.gdn_vh
    }
    #[inline]
    pub fn gdn_out_nsl(&self) -> usize {
        self.gdn_vd() / 1024
    }
    #[inline]
    pub fn gdn_state_bytes(&self) -> usize {
        self.gdn_vh * self.gdn_kd * self.gdn_vd_head * 4
    }
    #[allow(dead_code)]
    #[inline]
    pub fn gdn_state_bytes_f16(&self) -> usize {
        self.gdn_vh * self.gdn_kd * self.gdn_vd_head * 2
    }

    // ---- QSA geometry ----
    #[inline]
    pub fn qsa_qrows(&self) -> usize {
        2 * self.qsa_qh * self.qsa_hd
    }
    #[inline]
    pub fn qsa_kvrows(&self) -> usize {
        self.qsa_kvh * self.qsa_hd
    }
    #[inline]
    pub fn qsa_astr(&self) -> usize {
        self.qsa_qrows() + 2 * self.qsa_kvrows()
    }
    #[inline]
    pub fn qsa_out_dim(&self) -> usize {
        self.qsa_qh * self.qsa_hd
    }
    #[inline]
    pub fn qsa_out_nsl(&self) -> usize {
        self.qsa_out_dim() / 1024
    }
    #[allow(dead_code)]
    #[inline]
    pub fn qsa_gqa(&self) -> usize {
        self.qsa_qh / self.qsa_kvh
    }
    /// Exact `self_attn.indexer.index_qk_proj` output rows: `(idx_nh + idx_kvh) * idx_hd`.
    /// For BOTH `Qwen3.8-Flash-Next` and `Qwen4-35B-A3B`: `(4 + 1) * 128 = 640` (distinct from `sh_inter=512` on 35B).
    #[inline]
    pub fn idx_qk_out(&self) -> usize {
        (self.idx_nh + self.idx_kvh) * self.idx_hd
    }
    #[inline]
    pub fn idx_q_dim(&self) -> usize {
        self.idx_nh * self.idx_hd
    }
    #[allow(dead_code)]
    #[inline]
    pub fn idx_k_dim(&self) -> usize {
        self.idx_kvh * self.idx_hd
    }
    #[inline]
    pub fn mix_out_max(&self) -> usize {
        self.gdn_vd().max(self.qsa_out_dim())
    }
    /// Widest STQ dense K6 input `K` (`d`, GDN / attention `out`, shared `down` = `sh_inter`): `stq_xp` row width.
    pub fn stq_dense_k_max(&self) -> usize {
        self.d.max(self.mix_out_max()).max(self.sh_inter)
    }
    #[inline]
    pub fn mix_proj_max(&self) -> usize {
        self.gdn_proj().max(self.qsa_astr())
    }
    #[inline]
    pub fn mix_out_nsl_max(&self) -> usize {
        self.gdn_out_nsl().max(self.qsa_out_nsl())
    }

    // ---- PLE & LM head geometry ----
    #[allow(dead_code)]
    #[inline]
    pub fn ple_slot_bf16(&self) -> usize {
        self.ple_heads * self.ple_head_dim * 2
    }
    #[allow(dead_code)]
    #[inline]
    pub fn ple_slot_4bit(&self) -> usize {
        // 4-bit g32 row: dim/2 nibbles + (dim/32)*4 scale/bias bytes = dim * 5 / 8 per head -> 16 * dim * 5 / 8 = 10 * dim
        self.ple_heads * (self.ple_head_dim / 2 + (self.ple_head_dim / 32) * 4)
    }
    #[allow(dead_code)]
    #[inline]
    pub fn lm_g128(&self) -> usize {
        self.d / 128
    }
    #[inline]
    pub fn lm_ng64(&self) -> usize {
        self.d / 64
    }
    #[inline]
    pub fn is_125b_legacy(&self) -> bool {
        self.d == 2560 && self.hc_lr == 320 && self.inter == 640 && self.topk == 10
    }
    #[inline]
    pub fn is_35b(&self) -> bool {
        self.d == 2048 && self.ne == 256 && self.topk == 8 && self.inter == 512
    }

    /// Default Dinkelbach `Q38_DYN_C` per-step cost table (`w=1..6`, ms) selected by architecture.
    pub fn default_dyn_c(&self) -> &'static str {
        if self.is_35b() {
            "10.10,12.10,14.20,17.20,19.10,20.40"
        } else {
            "18.91,21.77,24.44,30.19,33.47,34.89"
        }
    }
}

static GLOBAL_CFG: OnceLock<ModelCfg> = OnceLock::new();

/// Initialize the process-wide `ModelCfg` from the checkpoint topology (idempotent if called with identical config).
pub fn init_global_cfg(cfg: ModelCfg) -> &'static ModelCfg {
    let was = GLOBAL_CFG.get_or_init(|| cfg.clone());
    assert_eq!(
        (was.nl, was.d, was.ne, was.topk, was.inter, was.gdn_vh, was.qsa_qh),
        (cfg.nl, cfg.d, cfg.ne, cfg.topk, cfg.inter, cfg.gdn_vh, cfg.qsa_qh),
        "ModelCfg already fixed to different architecture"
    );
    was
}

/// Active process-wide `ModelCfg`, defaulting to `Qwen3.8-Flash-Next` 125B when no checkpoint was loaded.
pub fn global_cfg() -> &'static ModelCfg {
    static DEFAULT_125B: OnceLock<ModelCfg> = OnceLock::new();
    GLOBAL_CFG
        .get()
        .unwrap_or_else(|| DEFAULT_125B.get_or_init(ModelCfg::qwen38_125b))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_cfg_presets_and_derived_dimensions() {
        let c35 = ModelCfg::qwen4_35b();
        c35.validate().expect("35b preset valid");
        assert_eq!(c35.nl, 40);
        assert_eq!(c35.d, 2048);
        assert_eq!(c35.h(), 8192);
        assert_eq!(c35.hc_lr, 256);
        assert_eq!(c35.ne, 256);
        assert_eq!(c35.topk, 8);
        assert_eq!(c35.inter, 512);
        assert_eq!(c35.sh_inter, 512);
        assert_eq!(c35.rsh(), 1280);
        assert_eq!(c35.rtr_tgs(), 32);
        assert_eq!(c35.gdn_key(), 2048);
        assert_eq!(c35.gdn_vd(), 4096);
        assert_eq!(c35.gdn_ch(), 8192);
        assert_eq!(c35.gdn_proj(), 12352);
        assert_eq!(c35.gdn_ft(), 6208);
        assert_eq!(c35.gdn_out_nsl(), 4);
        assert_eq!(c35.qsa_qrows(), 8192);
        assert_eq!(c35.qsa_astr(), 9216);
        assert_eq!(c35.qsa_out_dim(), 4096);
        assert_eq!(c35.qsa_gqa(), 8);
        assert_eq!(c35.idx_qk_out(), 640);
        assert_eq!(c35.ple_head_dim, 128);
        assert_eq!(c35.ple_slot_bf16(), 4096);
        assert_eq!(c35.ple_slot_4bit(), 1280);
        assert_eq!(c35.d_t16(), 128);
        assert_eq!(c35.i_t16(), 32);
        assert_eq!(c35.d_h128(), 16);
        assert_eq!(c35.i_h128(), 4);
        assert_eq!(c35.hc_nd_tgs(), 64);
        assert_eq!(c35.hc_mo_tgs(), 64);
        assert_eq!(c35.hc_part_elems(), 4096);
        assert_eq!(c35.hc_blk_elems(), 128);
        assert_eq!(c35.h_tgs256(), 32);

        let c125 = ModelCfg::qwen38_125b();
        c125.validate().expect("125b preset valid");
        assert_eq!(c125.h(), 10240);
        assert_eq!(c125.rsh(), 1792);
        assert_eq!(c125.gdn_vd(), 6144);
        assert_eq!(c125.gdn_ch(), 10240);
        assert_eq!(c125.gdn_proj(), 16480);
        assert_eq!(c125.gdn_ft(), 8288);
        assert_eq!(c125.gdn_out_nsl(), 6);
        assert_eq!(c125.qsa_qrows(), 12288);
        assert_eq!(c125.qsa_astr(), 13312);
        assert_eq!(c125.qsa_out_dim(), 6144);
        assert_eq!(c125.qsa_gqa(), 12);
        assert_eq!(c125.idx_qk_out(), 640);
        assert_eq!(c125.ple_head_dim, 160);
        assert_eq!(c125.ple_slot_bf16(), 5120);
        assert_eq!(c125.ple_slot_4bit(), 1600);
        assert_eq!(c125.hc_blk_elems(), 160);
    }

    #[test]
    fn model_cfg_parses_qwen4_35b_and_qwen38_125b_json() {
        let j35 = serde_json::json!({
            "model_type": "qwen4_moe",
            "text_config": {
                "model_type": "qwen4_moe_text",
                "num_hidden_layers": 40,
                "hidden_size": 2048,
                "hc_count": 4,
                "hc_lowrank": 256,
                "moe_intermediate_size": 512,
                "shared_expert_intermediate_size": 512,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "rms_norm_eps": 1e-6,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "indexer_n_heads": 4,
                "indexer_kv_heads": 1,
                "indexer_head_dim": 128,
                "indexer_compress_ratio": 4,
                "indexer_budget": 2048,
                "partial_rotary_factor": 0.25,
                "max_position_embeddings": 1048576,
                "rope_parameters": {
                    "rope_type": "default",
                    "rope_theta": 10000000.0,
                    "partial_rotary_factor": 0.25
                },
                "ple_layer_ids": [2],
                "ple_embed_dim": 2048,
                "ngram_size": 3,
                "heads_per_ngram": 8,
                "vocab_size": 248320
            }
        });
        let parsed = ModelCfg::from_topology_json(&j35).expect("parse Qwen4-35B-A3B json");
        assert_eq!(parsed, ModelCfg::qwen4_35b());
        assert!(!parsed.rope.is_yarn());
        assert_eq!(parsed.max_pos, 1_048_576);

        let real_125b_path = crate::test_assets::path("sushi_stq_4bpw_topology.json");
        let real_125b = std::path::Path::new(&real_125b_path);
        if real_125b.is_file() {
            let v: serde_json::Value =
                serde_json::from_slice(&std::fs::read(real_125b).unwrap()).unwrap();
            let c = ModelCfg::from_topology_json(&v).expect("parse real 125B config");
            assert_eq!(
                (c.nl, c.d, c.ne, c.topk, c.inter, c.ple_head_dim),
                (48, 2560, 512, 10, 640, 160)
            );
        }

        // Reject unsupported model_type and invalid tiling.
        let bad_mt =
            serde_json::json!({"model_type": "llama", "text_config": {"model_type": "llama"}});
        assert!(ModelCfg::from_topology_json(&bad_mt).is_err());

        let mut bad_d = ModelCfg::qwen4_35b();
        bad_d.d = 2100;
        assert!(bad_d.validate().is_err());

        // Finding #8: enforce 6 * topk <= 64 (topk <= 10) for M<=6 planner and 32 * topk <= 320 for M=32 prefill.
        let mut bad_topk = ModelCfg::qwen4_35b();
        bad_topk.topk = 11;
        assert!(bad_topk.validate().is_err());
        bad_topk.topk = 10;
        assert!(bad_topk.validate().is_ok());

        assert_eq!(
            ModelCfg::from_arch_flag("qwen4-35b").unwrap(),
            ModelCfg::qwen4_35b()
        );
        assert_eq!(
            ModelCfg::from_arch_flag("qwen3.8").unwrap(),
            ModelCfg::qwen38_125b()
        );
        assert!(ModelCfg::from_arch_flag("unknown-arch").is_err());
    }
}
