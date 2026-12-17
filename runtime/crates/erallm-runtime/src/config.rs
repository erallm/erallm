use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{Result, RuntimeError};
pub use crate::rope::RopeConfig;
use crate::rope::{parse_opt_f64_bounds, resolve_partial_rotary_factor};

/// Upper bound on transformer layer count supported by runtime configuration and per-layer masks.
pub const MAX_MODEL_LAYERS: usize = 4096;

/// Tensor storage / quantization data types supported across EraLLM.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DType {
    /// IEEE-754 binary32.
    F32,
    /// IEEE-754 binary16.
    F16,
    /// Brain floating-point 16-bit.
    Bf16,
    /// OCP FP8 E4M3FN (`1-4-3`, bias 7, max 448.0).
    Fp8E4M3Fn,
    /// Unsigned 8-bit integer.
    U8,
    /// Unsigned 16-bit integer (e.g., STQ trellis halfwords).
    U16,
    /// Unsigned 32-bit integer (e.g., packed affine quant words).
    U32,
    /// Signed 8-bit integer.
    I8,
    /// Signed 64-bit integer (`raw` index tensors, `FORMAT.md` `raw` dtype set).
    I64,
    /// Packed 4-bit affine quantization.
    Int4,
    /// 8-bit affine quantization.
    Int8,
    /// `trellis-w15` 15-bit trellis codebook payload.
    TrellisW15,
}

impl DType {
    /// Parse a HuggingFace Safetensors `dtype` string.
    pub fn from_safetensors_str(s: &str) -> Result<Self> {
        match s {
            "F32" => Ok(Self::F32),
            "F16" => Ok(Self::F16),
            "BF16" => Ok(Self::Bf16),
            "F8_E4M3" => Ok(Self::Fp8E4M3Fn),
            "U8" => Ok(Self::U8),
            "U16" => Ok(Self::U16),
            "U32" => Ok(Self::U32),
            "I8" => Ok(Self::I8),
            "I64" => Ok(Self::I64),
            other => Err(RuntimeError::Format(format!(
                "unsupported safetensors dtype '{other}'"
            ))),
        }
    }

    /// Fixed element size in bytes for uncompressed scalar storage types.
    pub fn elem_bytes(self) -> Option<usize> {
        match self {
            Self::I64 => Some(8),
            Self::F32 | Self::U32 => Some(4),
            Self::F16 | Self::Bf16 | Self::U16 => Some(2),
            Self::Fp8E4M3Fn | Self::U8 | Self::I8 | Self::Int8 => Some(1),
            Self::Int4 | Self::TrellisW15 => None,
        }
    }
}

/// Dual-architecture model configuration supporting `Qwen4-35B-A3B` (`qwen4_moe`) and the
/// experimental `qwen4_exp` architecture.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelConfig {
    /// HuggingFace `model_type` (`"qwen4_moe"` or `"qwen4_exp"`).
    pub model_type: String,
    /// Number of transformer layers (`40` for Qwen4-35B, `48` for Qwen3.8-125B).
    pub num_layers: usize,
    /// Model hidden dimension (`2048` or `2560`).
    pub hidden_size: usize,
    /// Hyper-connection stream count (must be `4`).
    pub hc_count: usize,
    /// Hyper-connection low-rank projection dimension (`256` or `320`).
    pub hc_lowrank: usize,
    /// Number of routed MoE experts (`256` or `512`).
    pub num_experts: usize,
    /// Routed active experts per token (`8` or `10`).
    pub top_k: usize,
    /// Routed expert intermediate size (`512` or `640`).
    pub moe_intermediate_size: usize,
    /// Shared expert intermediate size (`512` or `640`).
    pub shared_intermediate_size: usize,
    /// GDN key head count (`16`).
    pub gdn_key_heads: usize,
    /// GDN value head count (`32` or `48`).
    pub gdn_value_heads: usize,
    /// GDN key head dimension (`128`).
    pub gdn_key_head_dim: usize,
    /// GDN value head dimension (`128`).
    pub gdn_value_head_dim: usize,
    /// GDN causal depthwise convolution kernel width (`4`).
    pub gdn_conv_kernel: usize,
    /// Full-attention query head count (`16` or `24`).
    pub qsa_q_heads: usize,
    /// Full-attention KV head count (`2`).
    pub qsa_kv_heads: usize,
    /// Full-attention head dimension (`256`).
    pub qsa_head_dim: usize,
    /// Rotary dimension per QSA head (`64`).
    pub qsa_rot_dim: usize,
    /// Interval of full-attention layers (`4`).
    pub full_attn_interval: usize,
    /// Sparse attention indexer query head count (`4`).
    pub idx_num_heads: usize,
    /// Sparse attention indexer KV head count (`1`).
    pub idx_kv_heads: usize,
    /// Sparse attention indexer head dimension (`128`).
    pub idx_head_dim: usize,
    /// Sparse attention indexer block compression ratio (`4`).
    pub idx_compress_ratio: usize,
    /// Sparse attention indexer token budget (`2048`).
    pub idx_budget: usize,
    /// PLE embedding total dimension (`2048` or `2560`).
    pub ple_dim: usize,
    /// PLE head count (`16`).
    pub ple_heads: usize,
    /// PLE per-head dimension (`128` or `160`).
    pub ple_head_dim: usize,
    /// PLE conv kernel size (`4`).
    pub ple_conv_kernel: usize,
    /// 1-based layer numbers (not 0-based indices) where PLE is injected (`[2]`).
    pub ple_layer_ids: Vec<usize>,
    /// Vocabulary size (`248_320`).
    pub vocab: usize,
    /// RMSNorm epsilon (`1e-6`).
    pub rms_norm_eps: f32,
    /// Maximum position embeddings (`1_048_576`).
    pub max_position_embeddings: usize,
    /// Rotary positional embedding configuration.
    pub rope: RopeConfig,
}

impl ModelConfig {
    /// Verified preset for `Qwen4-35B-A3B` (`qwen4_moe`, `40L/2048/256E/k8/512`).
    pub fn qwen4_35b() -> Self {
        Self {
            model_type: "qwen4_moe".to_string(),
            num_layers: 40,
            hidden_size: 2048,
            hc_count: 4,
            hc_lowrank: 256,
            num_experts: 256,
            top_k: 8,
            moe_intermediate_size: 512,
            shared_intermediate_size: 512,
            gdn_key_heads: 16,
            gdn_value_heads: 32,
            gdn_key_head_dim: 128,
            gdn_value_head_dim: 128,
            gdn_conv_kernel: 4,
            qsa_q_heads: 16,
            qsa_kv_heads: 2,
            qsa_head_dim: 256,
            qsa_rot_dim: 64,
            full_attn_interval: 4,
            idx_num_heads: 4,
            idx_kv_heads: 1,
            idx_head_dim: 128,
            idx_compress_ratio: 4,
            idx_budget: 2048,
            ple_dim: 2048,
            ple_heads: 16,
            ple_head_dim: 128,
            ple_conv_kernel: 4,
            ple_layer_ids: vec![2],
            vocab: 248_320,
            rms_norm_eps: 1e-6,
            max_position_embeddings: 1_048_576,
            rope: RopeConfig::default_qwen4(),
        }
    }

    /// Verified preset for the experimental `qwen4_exp` architecture (`48L/2560/512E/k10/640`).
    pub fn qwen38_125b() -> Self {
        Self {
            model_type: "qwen4_exp".to_string(),
            num_layers: 48,
            hidden_size: 2560,
            hc_count: 4,
            hc_lowrank: 320,
            num_experts: 512,
            top_k: 10,
            moe_intermediate_size: 640,
            shared_intermediate_size: 640,
            gdn_key_heads: 16,
            gdn_value_heads: 48,
            gdn_key_head_dim: 128,
            gdn_value_head_dim: 128,
            gdn_conv_kernel: 4,
            qsa_q_heads: 24,
            qsa_kv_heads: 2,
            qsa_head_dim: 256,
            qsa_rot_dim: 64,
            full_attn_interval: 4,
            idx_num_heads: 4,
            idx_kv_heads: 1,
            idx_head_dim: 128,
            idx_compress_ratio: 4,
            idx_budget: 2048,
            ple_dim: 2560,
            ple_heads: 16,
            ple_head_dim: 160,
            ple_conv_kernel: 4,
            ple_layer_ids: vec![2],
            vocab: 248_320,
            rms_norm_eps: 1e-6,
            max_position_embeddings: 1_048_576,
            rope: RopeConfig::default_qwen4(),
        }
    }

    /// Select built-in architecture preset from a CLI `--arch` flag.
    pub fn from_arch_flag(flag: &str) -> Result<Self> {
        match flag.trim().to_ascii_lowercase().as_str() {
            "qwen4-35b" | "qwen4_35b" | "q4-35b" | "q4_35b" | "35b" | "qwen4_moe" | "qwen4-moe" => {
                Ok(Self::qwen4_35b())
            }
            "qwen3.8" | "qwen38" | "qwen3.8-125b" | "125b" | "qwen4_exp" | "qwen4-exp" => {
                Ok(Self::qwen38_125b())
            }
            other => Err(RuntimeError::Config(format!(
                "unknown --arch '{other}' (expected 'qwen4-35b' or 'qwen3.8')"
            ))),
        }
    }

    fn parse_u(tc: &Value, key: &str, def: usize) -> Result<usize> {
        match tc.get(key) {
            None | Some(Value::Null) => Ok(def),
            Some(v) => v
                .as_u64()
                .and_then(|x| usize::try_from(x).ok())
                .ok_or_else(|| {
                    RuntimeError::Config(format!(
                        "architecture.topology.{key} is not a non-negative integer"
                    ))
                }),
        }
    }

    fn resolve_model_type_and_base(cfg: &Value, tc: &Value) -> Result<(String, Self)> {
        let top_mt = cfg.get("model_type").and_then(Value::as_str).unwrap_or("");
        let txt_mt = tc
            .get("model_type")
            .and_then(Value::as_str)
            .unwrap_or(top_mt);
        let model_type = if !top_mt.is_empty() {
            top_mt.to_string()
        } else if !txt_mt.is_empty() {
            txt_mt.to_string()
        } else {
            "qwen4_exp".to_string()
        };
        let base = if model_type.contains("qwen4_moe") || txt_mt.contains("qwen4_moe") {
            Self::qwen4_35b()
        } else if model_type.is_empty()
            || model_type.contains("qwen4_exp")
            || txt_mt.contains("qwen4_exp")
        {
            Self::qwen38_125b()
        } else {
            return Err(RuntimeError::Config(format!(
                "unsupported model_type '{model_type}' (text_config='{txt_mt}'; expected qwen4_exp or qwen4_moe)"
            )));
        };
        Ok((model_type, base))
    }

    fn parse_ple_layer_ids(
        tc: &Value,
        default: Vec<usize>,
        num_layers: usize,
    ) -> Result<Vec<usize>> {
        match tc.get("ple_layer_ids") {
            None | Some(Value::Null) => Ok(default),
            Some(Value::Array(arr)) => arr
                .iter()
                .enumerate()
                .map(|(idx, x)| {
                    let pid = x
                        .as_u64()
                        .and_then(|n| usize::try_from(n).ok())
                        .ok_or_else(|| {
                            RuntimeError::Config("ple_layer_ids entry not u64".into())
                        })?;
                    if num_layers > 0 {
                        check_ple_layer_id(idx, pid, num_layers)?;
                    }
                    Ok(pid)
                })
                .collect(),
            Some(_) => Err(RuntimeError::Config(
                "architecture.topology.ple_layer_ids must be an array".into(),
            )),
        }
    }

    /// Parse and validate `ModelConfig` from a runtime text-config object (zero filesystem I/O).
    pub fn from_topology_json(cfg: &Value) -> Result<Self> {
        let tc = cfg.get("text_config").unwrap_or(cfg);
        let (model_type, base) = Self::resolve_model_type_and_base(cfg, tc)?;
        let u = |key: &str, def: usize| Self::parse_u(tc, key, def);

        let hidden_size = u("hidden_size", base.hidden_size)?;
        let moe_intermediate_size = u("moe_intermediate_size", base.moe_intermediate_size)?;
        let qsa_head_dim = u("head_dim", base.qsa_head_dim)?;
        let explicit_max_pos = match tc.get("max_position_embeddings") {
            None | Some(Value::Null) => None,
            Some(_) => Some(u("max_position_embeddings", base.max_position_embeddings)?),
        };
        let max_position_embeddings = explicit_max_pos.unwrap_or(base.max_position_embeddings);
        let partial_rot = resolve_partial_rotary_factor(tc)?;
        let qsa_rot_dim = ((qsa_head_dim as f64) * partial_rot).round() as usize;
        if qsa_rot_dim == 0 || !qsa_rot_dim.is_multiple_of(2) || qsa_rot_dim > qsa_head_dim {
            return Err(RuntimeError::Config(format!(
                "invalid rotary dimension qsa_rot_dim={qsa_rot_dim} for head_dim={qsa_head_dim} and partial_rotary_factor={partial_rot} (requires positive even <= head_dim)"
            )));
        }
        let rope = RopeConfig::from_topology_json_checked(cfg, qsa_rot_dim, explicit_max_pos)?;
        let rms_norm_eps = match tc.as_object() {
            Some(obj) => {
                let val = parse_opt_f64_bounds(
                    obj,
                    "rms_norm_eps",
                    "text_config.rms_norm_eps",
                    0.0,
                    f32::MAX as f64,
                )?
                .map_or(base.rms_norm_eps, |x| x as f32);
                if !val.is_finite() {
                    return Err(RuntimeError::Config(
                        "architecture.topology.rms_norm_eps overflows f32".into(),
                    ));
                }
                val
            }
            None => base.rms_norm_eps,
        };
        let ple_dim = u("ple_embed_dim", hidden_size)?;
        let ngram_size = u("ngram_size", 3)?;
        let heads_per_ngram = u("heads_per_ngram", 8)?;
        let ple_heads = ngram_size
            .checked_sub(1)
            .and_then(|n| n.checked_mul(heads_per_ngram))
            .ok_or_else(|| {
                RuntimeError::Config(format!(
                    "invalid PLE geometry: ngram_size={ngram_size}, heads_per_ngram={heads_per_ngram}"
                ))
            })?;
        if ple_heads == 0 || ple_dim % ple_heads != 0 {
            return Err(RuntimeError::Config(format!(
                "invalid PLE geometry: ple_embed_dim={ple_dim} not divisible by ple_heads={ple_heads}"
            )));
        }

        let num_layers = u("num_hidden_layers", base.num_layers)?;
        let ple_layer_ids = Self::parse_ple_layer_ids(tc, base.ple_layer_ids, num_layers)?;

        let out = Self {
            model_type,
            num_layers,
            hidden_size,
            hc_count: u("hc_count", base.hc_count)?,
            hc_lowrank: u("hc_lowrank", base.hc_lowrank)?,
            num_experts: u("num_experts", base.num_experts)?,
            top_k: u("num_experts_per_tok", base.top_k)?,
            moe_intermediate_size,
            shared_intermediate_size: u("shared_expert_intermediate_size", moe_intermediate_size)?,
            gdn_key_heads: u("linear_num_key_heads", base.gdn_key_heads)?,
            gdn_value_heads: u("linear_num_value_heads", base.gdn_value_heads)?,
            gdn_key_head_dim: u("linear_key_head_dim", base.gdn_key_head_dim)?,
            gdn_value_head_dim: u("linear_value_head_dim", base.gdn_value_head_dim)?,
            gdn_conv_kernel: u("linear_conv_kernel_dim", base.gdn_conv_kernel)?,
            qsa_q_heads: u("num_attention_heads", base.qsa_q_heads)?,
            qsa_kv_heads: u("num_key_value_heads", base.qsa_kv_heads)?,
            qsa_head_dim,
            qsa_rot_dim,
            full_attn_interval: u("full_attention_interval", base.full_attn_interval)?,
            idx_num_heads: u("indexer_n_heads", base.idx_num_heads)?,
            idx_kv_heads: u("indexer_kv_heads", base.idx_kv_heads)?,
            idx_head_dim: u("indexer_head_dim", base.idx_head_dim)?,
            idx_compress_ratio: u("indexer_compress_ratio", base.idx_compress_ratio)?,
            idx_budget: u("indexer_budget", base.idx_budget)?,
            ple_dim,
            ple_heads,
            ple_head_dim: ple_dim / ple_heads,
            ple_conv_kernel: u("ple_conv_kernel_size", base.ple_conv_kernel)?,
            ple_layer_ids,
            vocab: u("vocab_size", base.vocab)?,
            rms_norm_eps,
            max_position_embeddings,
            rope,
        };
        out.validate()?;
        Ok(out)
    }

    /// Enforce every tiling, head-ratio, and kernel invariant up front.
    pub fn validate(&self) -> Result<()> {
        if self.num_layers == 0 || self.num_layers > MAX_MODEL_LAYERS {
            return Err(RuntimeError::Config(format!(
                "num_layers={} out of range 1..={MAX_MODEL_LAYERS}",
                self.num_layers
            )));
        }
        if self.hc_count != 4 {
            return Err(RuntimeError::Config(format!(
                "hc_count={} unsupported (kernels require hc_count=4)",
                self.hc_count
            )));
        }
        if self.hidden_size == 0 || !self.hidden_size.is_multiple_of(256) {
            return Err(RuntimeError::Config(format!(
                "hidden_size={} must be a positive multiple of 256",
                self.hidden_size
            )));
        }
        if self.hc_lowrank == 0 || !self.hc_lowrank.is_multiple_of(64) {
            return Err(RuntimeError::Config(format!(
                "hc_lowrank={} must be a positive multiple of 64",
                self.hc_lowrank
            )));
        }
        if self.moe_intermediate_size == 0 || !self.moe_intermediate_size.is_multiple_of(128) {
            return Err(RuntimeError::Config(format!(
                "moe_intermediate_size={} must be a positive multiple of 128",
                self.moe_intermediate_size
            )));
        }
        if self.shared_intermediate_size == 0 || !self.shared_intermediate_size.is_multiple_of(128)
        {
            return Err(RuntimeError::Config(format!(
                "shared_intermediate_size={} must be a positive multiple of 128",
                self.shared_intermediate_size
            )));
        }
        if self.num_experts == 0
            || self.top_k == 0
            || self.top_k > 10
            || self.top_k > self.num_experts
        {
            return Err(RuntimeError::Config(format!(
                "invalid MoE routing: num_experts={}, top_k={} (requires 1 <= top_k <= min(10, num_experts))",
                self.num_experts, self.top_k
            )));
        }
        if self.gdn_key_heads == 0
            || self.gdn_value_heads == 0
            || !self.gdn_value_heads.is_multiple_of(self.gdn_key_heads)
        {
            return Err(RuntimeError::Config(format!(
                "gdn_value_heads={} must be a positive multiple of gdn_key_heads={}",
                self.gdn_value_heads, self.gdn_key_heads
            )));
        }
        if self.qsa_kv_heads == 0
            || self.qsa_q_heads == 0
            || !self.qsa_q_heads.is_multiple_of(self.qsa_kv_heads)
        {
            return Err(RuntimeError::Config(format!(
                "qsa_q_heads={} must be a positive multiple of qsa_kv_heads={}",
                self.qsa_q_heads, self.qsa_kv_heads
            )));
        }
        if self.qsa_rot_dim == 0
            || !self.qsa_rot_dim.is_multiple_of(2)
            || self.qsa_rot_dim > self.qsa_head_dim
        {
            return Err(RuntimeError::Config(format!(
                "qsa_rot_dim={} must be positive even and <= qsa_head_dim={}",
                self.qsa_rot_dim, self.qsa_head_dim
            )));
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps < 0.0 {
            return Err(RuntimeError::Config(format!(
                "rms_norm_eps={} must be finite and >= 0",
                self.rms_norm_eps
            )));
        }
        if self.full_attn_interval == 0 {
            return Err(RuntimeError::Config(
                "full_attn_interval must be > 0".into(),
            ));
        }
        if self.vocab == 0 {
            return Err(RuntimeError::Config("vocab must be > 0".into()));
        }
        Ok(())
    }

    /// Total hyper-connection hidden width (`hc_count * hidden_size`).
    pub fn hc_dim(&self) -> usize {
        self.hc_count * self.hidden_size
    }

    /// Whether layer index `l` is a full QSA attention layer (vs GDN linear-attention).
    pub fn is_full_attn_layer(&self, layer: usize) -> bool {
        (layer + 1).is_multiple_of(self.full_attn_interval)
    }

    /// Whether this config matches the 125B Qwen3.8 (`qwen4_exp`) geometry.
    pub fn is_qwen38_125b(&self) -> bool {
        self.hidden_size == 2560 && self.num_experts == 512 && self.num_layers == 48
    }

    /// Whether this config matches the 35B Qwen4 (`qwen4_moe`) geometry.
    pub fn is_qwen4_35b(&self) -> bool {
        self.hidden_size == 2048 && self.num_experts == 256 && self.num_layers == 40
    }
}

/// Validate one explicitly supplied 1-based PLE layer id against `1..=num_layers`.
pub(crate) fn check_ple_layer_id(idx: usize, pid: usize, num_layers: usize) -> Result<()> {
    if pid == 0 || pid > num_layers {
        return Err(RuntimeError::Config(format!(
            "architecture.topology.ple_layer_ids[{idx}]={pid} out of 1-based range 1..={num_layers}"
        )));
    }
    Ok(())
}
