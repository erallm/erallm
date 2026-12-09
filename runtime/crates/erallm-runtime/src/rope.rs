use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{Result, RuntimeError};

/// Rotary positional embedding configuration (`Default` vs `YaRN`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum RopeConfig {
    /// Standard partial rotary embedding (`theta = 1e7`, `rot_dim = 64` for Qwen4).
    Default {
        /// RoPE base frequency.
        theta: f64,
        /// Number of rotary dimensions per attention head.
        rot_dim: usize,
    },
    /// YaRN extended-context rotary embedding.
    Yarn {
        /// RoPE base frequency.
        theta: f64,
        /// Number of rotary dimensions per attention head.
        rot_dim: usize,
        /// Context extension scaling factor.
        factor: f64,
        /// Pre-extension context length.
        original_max_position_embeddings: usize,
        /// High-frequency ramp boundary.
        beta_fast: f64,
        /// Low-frequency ramp boundary.
        beta_slow: f64,
        /// Attention logit temperature scale.
        mscale: f64,
    },
}

fn yarn_mscale_from_factor(scale: f64, mscale: f64) -> f64 {
    if scale <= 1.0 {
        1.0
    } else {
        0.1 * mscale * scale.ln() + 1.0
    }
}

fn yarn_find_correction_dim(num_rotations: f64, dim: usize, base: f64, max_pos: usize) -> f64 {
    (dim as f64 * (max_pos as f64 / (num_rotations * 2.0 * std::f64::consts::PI)).ln())
        / (2.0 * base.ln())
}

pub(crate) fn parse_opt_f64_bounds(
    obj: &serde_json::Map<String, Value>,
    key: &str,
    label: &str,
    lo: f64,
    hi: f64,
) -> Result<Option<f64>> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => {
            let x = v.as_f64().ok_or_else(|| {
                RuntimeError::Config(format!("topology {label} must be a finite number"))
            })?;
            if !x.is_finite() || x < lo || x > hi {
                return Err(RuntimeError::Config(format!(
                    "topology {label}={x} out of range {lo}..={hi}"
                )));
            }
            Ok(Some(x))
        }
    }
}

pub(crate) fn resolve_partial_rotary_factor(tc: &Value) -> Result<f64> {
    let rp_prf = match tc.get("rope_parameters") {
        None | Some(Value::Null) => None,
        Some(Value::Object(rp)) => parse_opt_f64_bounds(
            rp,
            "partial_rotary_factor",
            "rope_parameters.partial_rotary_factor",
            0.0,
            1.0,
        )?,
        Some(_) => {
            return Err(RuntimeError::Config(
                "architecture.topology.rope_parameters must be an object".into(),
            ));
        }
    };
    let tc_prf = match tc.as_object() {
        Some(obj) => parse_opt_f64_bounds(
            obj,
            "partial_rotary_factor",
            "text_config.partial_rotary_factor",
            0.0,
            1.0,
        )?,
        None => None,
    };
    Ok(rp_prf.or(tc_prf).unwrap_or(0.25))
}

impl RopeConfig {
    /// Default native Qwen4 RoPE (`theta = 1e7`, `rot_dim = 64`).
    pub fn default_qwen4() -> Self {
        Self::Default {
            theta: 1e7,
            rot_dim: 64,
        }
    }

    /// Strict fallible RoPE parser sharing one validated `rot_dim` with [`crate::ModelConfig`].
    pub(crate) fn from_topology_json_checked(
        cfg: &Value,
        rot_dim: usize,
        explicit_max_pos: Option<usize>,
    ) -> Result<Self> {
        let tc = cfg.get("text_config").unwrap_or(cfg);
        let rp_obj = match tc.get("rope_parameters") {
            None | Some(Value::Null) => None,
            Some(Value::Object(obj)) => Some(obj),
            Some(_) => {
                return Err(RuntimeError::Config(
                    "architecture.topology.rope_parameters must be an object".into(),
                ));
            }
        };
        let rp_theta = match rp_obj {
            Some(rp) => parse_opt_f64_bounds(
                rp,
                "rope_theta",
                "rope_parameters.rope_theta",
                f64::MIN_POSITIVE,
                f64::MAX,
            )?,
            None => None,
        };
        let tc_theta = match tc.as_object() {
            Some(obj) => parse_opt_f64_bounds(
                obj,
                "rope_theta",
                "text_config.rope_theta",
                f64::MIN_POSITIVE,
                f64::MAX,
            )?,
            None => None,
        };
        let theta = rp_theta.or(tc_theta).unwrap_or(1e7);
        let rope_type = match rp_obj.and_then(|r| r.get("rope_type")) {
            None | Some(Value::Null) => "default",
            Some(Value::String(s)) => s.as_str(),
            Some(_) => {
                return Err(RuntimeError::Config(
                    "topology rope_parameters.rope_type must be a string".into(),
                ));
            }
        };
        match rope_type {
            "default" => Ok(Self::Default { theta, rot_dim }),
            "yarn" => {
                let rp = rp_obj.ok_or_else(|| {
                    RuntimeError::Config("topology YaRN requires rope_parameters object".into())
                })?;
                Self::parse_yarn(rp, theta, rot_dim, explicit_max_pos)
            }
            other => Err(RuntimeError::Config(format!(
                "unsupported topology rope_parameters.rope_type '{other}' (expected 'default' or 'yarn')"
            ))),
        }
    }

    fn parse_yarn(
        rp_obj: &serde_json::Map<String, Value>,
        theta: f64,
        rot_dim: usize,
        explicit_max_pos: Option<usize>,
    ) -> Result<Self> {
        let orig = match rp_obj.get("original_max_position_embeddings") {
            None | Some(Value::Null) => 262_144usize,
            Some(v) => v
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| {
                    RuntimeError::Config(
                        "topology rope_parameters.original_max_position_embeddings must be a positive integer"
                            .into(),
                    )
                })?,
        };
        if orig == 0 {
            return Err(RuntimeError::Config(
                "topology rope_parameters.original_max_position_embeddings must be > 0".into(),
            ));
        }
        let factor = match parse_opt_f64_bounds(
            rp_obj,
            "factor",
            "rope_parameters.factor",
            f64::MIN_POSITIVE,
            f64::MAX,
        )? {
            Some(f) => f,
            None => {
                let max_pos = explicit_max_pos.unwrap_or(orig);
                if max_pos == 0 {
                    return Err(RuntimeError::Config(
                        "topology YaRN requires positive max_position_embeddings when factor is omitted"
                            .into(),
                    ));
                }
                (max_pos as f64) / (orig as f64)
            }
        };
        if !factor.is_finite() || factor <= 0.0 {
            return Err(RuntimeError::Config(format!(
                "invalid topology rope_parameters.factor={factor}"
            )));
        }
        if factor > 1.0 && theta <= 1.0 {
            return Err(RuntimeError::Config(format!(
                "topology YaRN with factor={factor} requires rope_theta > 1.0, got {theta}"
            )));
        }
        let beta_fast = parse_opt_f64_bounds(
            rp_obj,
            "beta_fast",
            "rope_parameters.beta_fast",
            f64::MIN_POSITIVE,
            f64::MAX,
        )?
        .unwrap_or(32.0);
        let beta_slow = parse_opt_f64_bounds(
            rp_obj,
            "beta_slow",
            "rope_parameters.beta_slow",
            f64::MIN_POSITIVE,
            f64::MAX,
        )?
        .unwrap_or(1.0);
        let af = parse_opt_f64_bounds(
            rp_obj,
            "attention_factor",
            "rope_parameters.attention_factor",
            f64::MIN_POSITIVE,
            f32::MAX as f64,
        )?;
        let ms = parse_opt_f64_bounds(
            rp_obj,
            "mscale",
            "rope_parameters.mscale",
            -f64::MAX,
            f64::MAX,
        )?;
        let ms_all = parse_opt_f64_bounds(
            rp_obj,
            "mscale_all_dim",
            "rope_parameters.mscale_all_dim",
            -f64::MAX,
            f64::MAX,
        )?;
        let mscale = if let Some(af_val) = af {
            af_val
        } else if let (Some(ms_val), Some(ms_all_val)) = (ms, ms_all) {
            yarn_mscale_from_factor(factor, ms_val) / yarn_mscale_from_factor(factor, ms_all_val)
        } else {
            yarn_mscale_from_factor(factor, 1.0)
        };
        let mscale_f32 = mscale as f32;
        if !mscale.is_finite() || mscale <= 0.0 || !mscale_f32.is_finite() || mscale_f32 <= 0.0 {
            return Err(RuntimeError::Config(format!(
                "invalid derived YaRN mscale={mscale} (must be finite positive f32)"
            )));
        }
        Ok(Self::Yarn {
            theta,
            rot_dim,
            factor,
            original_max_position_embeddings: orig,
            beta_fast,
            beta_slow,
            mscale,
        })
    }

    /// Parse RoPE settings from a runtime configuration document or its `text_config` object.
    pub fn from_topology_json(cfg: &Value) -> Self {
        let tc = cfg.get("text_config").unwrap_or(cfg);
        let head_dim = tc.get("head_dim").and_then(Value::as_u64).unwrap_or(256) as usize;
        let explicit_max_pos = tc
            .get("max_position_embeddings")
            .and_then(Value::as_u64)
            .and_then(|n| usize::try_from(n).ok());
        let prf = resolve_partial_rotary_factor(tc).unwrap_or(0.25);
        let rot_dim = (head_dim as f64 * prf).round() as usize;
        Self::from_topology_json_checked(cfg, rot_dim, explicit_max_pos).unwrap_or(Self::Default {
            theta: 1e7,
            rot_dim,
        })
    }

    /// Number of rotary dimensions.
    pub fn rot_dim(&self) -> usize {
        match *self {
            Self::Default { rot_dim, .. } | Self::Yarn { rot_dim, .. } => rot_dim,
        }
    }

    /// RoPE base `theta`.
    pub fn theta(&self) -> f64 {
        match *self {
            Self::Default { theta, .. } | Self::Yarn { theta, .. } => theta,
        }
    }

    /// Attention temperature scale (`1.0` for default RoPE).
    pub fn mscale(&self) -> f64 {
        match *self {
            Self::Default { .. } => 1.0,
            Self::Yarn { mscale, .. } => mscale,
        }
    }

    /// Whether YaRN scaling (`factor > 1.0`) is active.
    pub fn is_yarn(&self) -> bool {
        matches!(self, Self::Yarn { factor, .. } if *factor > 1.0)
    }

    /// Integer `[low, high]` correction ramp bounds for YaRN.
    pub fn ramp_bounds(&self) -> Option<(usize, usize)> {
        match *self {
            Self::Default { .. } => None,
            Self::Yarn {
                theta,
                rot_dim,
                factor,
                original_max_position_embeddings,
                beta_fast,
                beta_slow,
                ..
            } => {
                if factor <= 1.0 {
                    return None;
                }
                let half = rot_dim / 2;
                let low = yarn_find_correction_dim(
                    beta_fast,
                    rot_dim,
                    theta,
                    original_max_position_embeddings,
                )
                .floor()
                .max(0.0) as usize;
                let high = (yarn_find_correction_dim(
                    beta_slow,
                    rot_dim,
                    theta,
                    original_max_position_embeddings,
                )
                .ceil()
                .max(0.0) as usize)
                    .min(half.saturating_sub(1));
                Some((low, high))
            }
        }
    }

    /// Inverse frequencies of length `rot_dim / 2` in `f64`.
    pub fn inv_freq(&self) -> Vec<f64> {
        let half = self.rot_dim() / 2;
        let rot = self.rot_dim() as f64;
        let theta = self.theta();
        match *self {
            Self::Default { .. } => (0..half)
                .map(|j| 1.0 / theta.powf(2.0 * j as f64 / rot))
                .collect(),
            Self::Yarn { factor, .. } => {
                let extra: Vec<f64> = (0..half)
                    .map(|j| 1.0 / theta.powf(2.0 * j as f64 / rot))
                    .collect();
                if factor <= 1.0 {
                    return extra;
                }
                let Some((low, high)) = self.ramp_bounds() else {
                    return extra;
                };
                let denom = ((high as f64) - (low as f64)).max(1e-3);
                (0..half)
                    .map(|j| {
                        let linear = (((j as f64) - (low as f64)) / denom).clamp(0.0, 1.0);
                        let ramp_extrap = 1.0 - linear;
                        let inter = extra[j] / factor;
                        inter * (1.0 - ramp_extrap) + extra[j] * ramp_extrap
                    })
                    .collect()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use crate::ModelConfig;

    #[test]
    fn from_topology_json_rejects_f32_eps_overflow_unsupported_rope_odd_rot_and_bad_yarn() {
        let inf_eps = json!({"model_type": "qwen4_moe", "text_config": {"rms_norm_eps": 1e100}});
        assert!(ModelConfig::from_topology_json(&inf_eps).is_err());

        let linear_rope = json!({
            "model_type": "qwen4_moe",
            "text_config": {"rope_parameters": {"rope_type": "linear"}}
        });
        let err = ModelConfig::from_topology_json(&linear_rope).unwrap_err();
        assert!(err.to_string().contains("rope_type"), "unexpected: {err}");

        let odd_rot = json!({
            "model_type": "qwen4_moe",
            "text_config": {"head_dim": 256, "partial_rotary_factor": 0.00390625}
        });
        let err = ModelConfig::from_topology_json(&odd_rot).unwrap_err();
        assert!(err.to_string().contains("qsa_rot_dim"), "unexpected: {err}");

        let zero_orig_yarn = json!({
            "model_type": "qwen4_moe",
            "text_config": {
                "max_position_embeddings": 4096,
                "rope_parameters": {
                    "rope_type": "yarn",
                    "original_max_position_embeddings": 0
                }
            }
        });
        assert!(ModelConfig::from_topology_json(&zero_orig_yarn).is_err());

        let zero_denom_yarn = json!({
            "model_type": "qwen4_moe",
            "text_config": {
                "rope_parameters": {
                    "rope_type": "yarn",
                    "factor": std::f64::consts::E.powf(10.0),
                    "mscale": 1.0,
                    "mscale_all_dim": -1.0
                }
            }
        });
        assert!(ModelConfig::from_topology_json(&zero_denom_yarn).is_err());

        let unit_theta_yarn = json!({
            "model_type": "qwen4_moe",
            "text_config": {
                "rope_parameters": {
                    "rope_type": "yarn",
                    "factor": 2.0,
                    "rope_theta": 1.0
                }
            }
        });
        assert!(ModelConfig::from_topology_json(&unit_theta_yarn).is_err());

        let underflow_mscale = json!({
            "model_type": "qwen4_moe",
            "rope_parameters": {
                "rope_type": "yarn",
                "factor": 2.0,
                "attention_factor": 1e-100
            }
        });
        assert!(ModelConfig::from_topology_json(&underflow_mscale).is_err());

        let omitted_ctx_yarn = json!({
            "model_type": "qwen4_moe",
            "rope_parameters": { "rope_type": "yarn" }
        });
        let mc = ModelConfig::from_topology_json(&omitted_ctx_yarn).unwrap();
        let rc = super::RopeConfig::from_topology_json(&omitted_ctx_yarn);
        assert_eq!(mc.rope, rc);
        assert!(!mc.rope.is_yarn());
        assert_eq!(mc.max_position_embeddings, 1_048_576);
    }
}
