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
    /// `architecture.topology.norm_convention == "zero_centred"`: the 12 plus-one RMSNorm families store the exact HF
    /// zero-centred BF16 `w` and kernels apply FP32 `1.0f + float(w)` (`NORM_OFF = 1.0f`); `false` = folded `bf16(1 + w)`.
    pub norm_zero_centred: bool,
    pub max_pos: usize,
    pub rope: RopeConfig,
    /// Opt-in calibrated probit soft-boundary routing (`None` = hard top-K, byte-identical baseline MSL).
    /// When set, [`Self::topk`] is the runtime slot count `base_topk() + 1`.
    pub probit: Option<crate::probit::ProbitCfg>,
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
            norm_zero_centred: false,
            max_pos: 1_048_576,
            rope: RopeConfig::default_qwen4(),
            probit: None,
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
            norm_zero_centred: false,
            max_pos: 1_048_576,
            rope: RopeConfig::default_qwen4(),
            probit: None,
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
        let norm_zero_centred = match tc.get("norm_convention") {
            None | Some(serde_json::Value::Null) => false,
            Some(serde_json::Value::String(v)) if v == "plus_one_bf16" => false,
            Some(serde_json::Value::String(v)) if v == "zero_centred" => true,
            Some(other) => {
                return Err(format!(
                    "unsupported architecture.topology.norm_convention: {other} (expected \"plus_one_bf16\" or \"zero_centred\")"
                ))
            }
        };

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
            norm_zero_centred,
            max_pos,
            rope,
            probit: None,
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
        self.d == 2560 && self.hc_lr == 320 && self.inter == 640 && self.base_topk() == 10
    }
    #[inline]
    pub fn is_35b(&self) -> bool {
        self.d == 2048 && self.ne == 256 && self.base_topk() == 8 && self.inter == 512
    }
    /// Checkpoint top-K (`num_experts_per_tok`); `topk` is one larger while probit routing is enabled.
    #[inline]
    pub fn base_topk(&self) -> usize {
        self.topk - usize::from(self.probit.is_some())
    }
    /// `sigma_l` bits for the router kernels' `cfg.w` (`0` = hard top-K + sentinel when probit is off / outside the trunk).
    #[inline]
    pub fn probit_sigma_bits(&self, layer_idx: usize) -> u32 {
        self.probit.as_ref().map_or(0, |p| p.sigma_bits(layer_idx))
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

/// Check that two configs share the same checkpoint topology (ignoring runtime probit slot expansion).
pub(crate) fn assert_topology_matches(was: &ModelCfg, raw: &ModelCfg) {
    assert_eq!(
        (
            was.nl,
            was.d,
            was.ne,
            was.base_topk(),
            was.inter,
            was.gdn_vh,
            was.qsa_qh
        ),
        (
            raw.nl,
            raw.d,
            raw.ne,
            raw.base_topk(),
            raw.inter,
            raw.gdn_vh,
            raw.qsa_qh
        ),
        "ModelCfg already fixed to different architecture"
    );
    assert_eq!(
        was.norm_zero_centred, raw.norm_zero_centred,
        "ModelCfg already fixed to a different norm_convention (compiled NORM_OFF)"
    );
}

/// Initialize the process-wide `ModelCfg` from the checkpoint topology (idempotent if called with identical config).
pub fn init_global_cfg(cfg: ModelCfg) -> &'static ModelCfg {
    let was = GLOBAL_CFG.get_or_init(|| cfg.clone());
    assert_topology_matches(was, &cfg);
    assert_eq!(
        was.topk, cfg.topk,
        "ModelCfg already fixed to different topk"
    );
    assert_eq!(
        was.probit, cfg.probit,
        "ModelCfg already fixed to a different probit routing config (compiled STQ_PROBIT_* constants)"
    );
    was
}

/// Initialize the process-wide `ModelCfg` from raw checkpoint topology JSON (`read_cfg`).
///
/// When `MetalBackend::open` already pinned `GLOBAL_CFG` with opt-in probit routing applied (`topk = base_topk + 1`),
/// this preserves the pinned probit configuration while still enforcing exact checkpoint topology parity.
pub fn init_global_cfg_from_topology(raw: ModelCfg) -> &'static ModelCfg {
    assert!(
        raw.probit.is_none(),
        "raw topology config must not carry probit"
    );
    let was = GLOBAL_CFG.get_or_init(|| raw.clone());
    assert_topology_matches(was, &raw);
    was
}

/// Active process-wide `ModelCfg`, defaulting to `Qwen3.8-Flash-Next` 125B when no checkpoint was loaded.
pub fn global_cfg() -> &'static ModelCfg {
    static DEFAULT_125B: OnceLock<ModelCfg> = OnceLock::new();
    GLOBAL_CFG
        .get()
        .unwrap_or_else(|| DEFAULT_125B.get_or_init(ModelCfg::qwen38_125b))
}

/// MSL prelude defining `NORM_OFF` (added in FP32 to every plus-one RMSNorm gamma read: `float(w) + NORM_OFF`).
/// Guarded so several generators can share one library; the first definition in a source wins.
pub fn norm_off_msl_for(zero_centred: bool) -> String {
    format!(
        "\n#ifndef ERALLM_NORM_OFF_DEFINED\n#define ERALLM_NORM_OFF_DEFINED\nconstant constexpr float NORM_OFF = {};\n#endif\n",
        if zero_centred { "1.0f" } else { "0.0f" }
    )
}

/// Wrapper suffix of every plus-one RMSNorm gamma read in the MSL generator templates: `(<gamma> + NORM_OFF)`.
const NORM_OFF_TAG: &str = " + NORM_OFF)";

/// Applies the RMSNorm convention to a generator template whose plus-one gamma reads are written `(<gamma> + NORM_OFF)`.
/// Zero-centred: prepends the guarded `NORM_OFF = 1.0f` prelude (exact FP32 `1.0f + float(w)`). Legacy plus-one: unwraps
/// every `(<gamma> + NORM_OFF)` back to `<gamma>` and adds no prelude, so legacy MSL stays byte-identical to the
/// pre-Recipe-B generators (`shaders/MSL_MANIFEST.sha256`).
pub fn norm_msl_for(src: &str, zero_centred: bool) -> String {
    if zero_centred {
        return norm_off_msl_for(true) + src;
    }
    let mut out = String::with_capacity(src.len());
    let mut rest = src;
    while let Some(i) = rest.find(NORM_OFF_TAG) {
        let head = &rest[..i];
        let mut depth = 0usize;
        let open = head
            .char_indices()
            .rev()
            .find(|&(_, c)| match c {
                ')' => {
                    depth += 1;
                    false
                }
                '(' if depth == 0 => true,
                '(' => {
                    depth -= 1;
                    false
                }
                _ => false,
            })
            .map(|(j, _)| j)
            .unwrap_or_else(|| panic!("NORM_OFF wrapper without '(' before byte {i}"));
        out.push_str(&head[..open]);
        out.push_str(&head[open + 1..]);
        rest = &rest[i + NORM_OFF_TAG.len()..];
    }
    out.push_str(rest);
    assert!(
        !out.contains("NORM_OFF"),
        "legacy MSL still references NORM_OFF outside `(<gamma> + NORM_OFF)`"
    );
    out
}

#[cfg(test)]
thread_local! {
    static TEST_NORM_ZERO_CENTRED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Run `f` with a thread-local override for [`norm_msl`] so tests can build and compile full
/// zero-centred (`true`) or legacy (`false`) MSL libraries without mutating the process `OnceLock`.
#[cfg(test)]
pub(crate) fn with_test_norm_zero_centred<R>(zc: bool, f: impl FnOnce() -> R) -> R {
    struct Guard(Option<bool>);
    impl Drop for Guard {
        fn drop(&mut self) {
            TEST_NORM_ZERO_CENTRED.with(|c| c.set(self.0));
        }
    }
    let prev = TEST_NORM_ZERO_CENTRED.with(|c| c.replace(Some(zc)));
    let _g = Guard(prev);
    f()
}

/// [`norm_msl_for`] with the process-wide checkpoint convention ([`ModelCfg::norm_zero_centred`]).
pub fn norm_msl(src: String) -> String {
    #[cfg(test)]
    let zc = TEST_NORM_ZERO_CENTRED
        .with(|c| c.get())
        .unwrap_or_else(|| global_cfg().norm_zero_centred);
    #[cfg(not(test))]
    let zc = global_cfg().norm_zero_centred;
    norm_msl_for(&src, zc)
}

#[cfg(test)]
#[path = "model_cfg_tests.rs"]
mod tests;
