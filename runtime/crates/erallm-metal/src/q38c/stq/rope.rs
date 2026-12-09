use super::*;

// ---------------------------------------------------------------------------
// RoPE configuration (`Default` vs `YaRN`)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub enum RopeConfig {
    Default {
        theta: f64,
        rot_dim: usize,
    },
    Yarn {
        theta: f64,
        rot_dim: usize,
        factor: f64,
        original_max_position_embeddings: usize,
        beta_fast: f64,
        beta_slow: f64,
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

impl RopeConfig {
    pub fn default_qwen4() -> Self {
        RopeConfig::Default {
            theta: 1e7,
            rot_dim: 64,
        }
    }

    /// Parse `RopeConfig` from the checkpoint document (accepts either top-level config with `text_config` or `text_config` directly).
    pub fn from_topology_json(cfg: &serde_json::Value) -> Self {
        let tc = cfg.get("text_config").unwrap_or(cfg);
        let head_dim = tc.get("head_dim").and_then(|v| v.as_u64()).unwrap_or(256) as usize;
        let rp = tc.get("rope_parameters");
        let prf = rp
            .and_then(|r| r.get("partial_rotary_factor"))
            .or_else(|| tc.get("partial_rotary_factor"))
            .and_then(|v| v.as_f64())
            .unwrap_or(0.25);
        let rot_dim = (head_dim as f64 * prf).round() as usize;
        let theta = rp
            .and_then(|r| r.get("rope_theta"))
            .or_else(|| tc.get("rope_theta"))
            .and_then(|v| v.as_f64())
            .unwrap_or(1e7);
        let rope_type = rp
            .and_then(|r| r.get("rope_type"))
            .and_then(|v| v.as_str())
            .unwrap_or("default");

        if rope_type == "yarn" {
            let rp = rp.unwrap();
            let orig = rp
                .get("original_max_position_embeddings")
                .and_then(|v| v.as_u64())
                .unwrap_or(262_144) as usize;
            let factor = rp
                .get("factor")
                .and_then(|v| v.as_f64())
                .unwrap_or_else(|| {
                    let max_pos = tc
                        .get("max_position_embeddings")
                        .and_then(|v| v.as_f64())
                        .unwrap_or(orig as f64);
                    max_pos / orig as f64
                });
            let beta_fast = rp.get("beta_fast").and_then(|v| v.as_f64()).unwrap_or(32.0);
            let beta_slow = rp.get("beta_slow").and_then(|v| v.as_f64()).unwrap_or(1.0);
            let mscale = if let Some(af) = rp.get("attention_factor").and_then(|v| v.as_f64()) {
                af
            } else if let (Some(ms), Some(ms_all)) = (
                rp.get("mscale").and_then(|v| v.as_f64()),
                rp.get("mscale_all_dim").and_then(|v| v.as_f64()),
            ) {
                yarn_mscale_from_factor(factor, ms) / yarn_mscale_from_factor(factor, ms_all)
            } else {
                yarn_mscale_from_factor(factor, 1.0)
            };
            RopeConfig::Yarn {
                theta,
                rot_dim,
                factor,
                original_max_position_embeddings: orig,
                beta_fast,
                beta_slow,
                mscale,
            }
        } else {
            RopeConfig::Default { theta, rot_dim }
        }
    }

    pub fn rot_dim(&self) -> usize {
        match *self {
            RopeConfig::Default { rot_dim, .. } | RopeConfig::Yarn { rot_dim, .. } => rot_dim,
        }
    }

    pub fn theta(&self) -> f64 {
        match *self {
            RopeConfig::Default { theta, .. } | RopeConfig::Yarn { theta, .. } => theta,
        }
    }

    pub fn mscale(&self) -> f64 {
        match *self {
            RopeConfig::Default { .. } => 1.0,
            RopeConfig::Yarn { mscale, .. } => mscale,
        }
    }

    pub fn is_yarn(&self) -> bool {
        matches!(self, RopeConfig::Yarn { factor, .. } if *factor > 1.0)
    }

    /// Integer `[low, high]` correction ramp bounds for YaRN (matches HF `truncate=True` / Sushi `[14, 22]`).
    pub fn ramp_bounds(&self) -> Option<(usize, usize)> {
        match *self {
            RopeConfig::Default { .. } => None,
            RopeConfig::Yarn {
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
                    .min(half - 1);
                Some((low, high))
            }
        }
    }

    /// Inverse frequencies of length `rot_dim / 2` in f64.
    /// `Default` is bit-identical to `1.0 / theta.powf(2.0 * j / rot_dim)`.
    pub fn inv_freq(&self) -> Vec<f64> {
        let half = self.rot_dim() / 2;
        let rot = self.rot_dim() as f64;
        let theta = self.theta();
        match *self {
            RopeConfig::Default { .. } => (0..half)
                .map(|j| 1.0 / theta.powf(2.0 * j as f64 / rot))
                .collect(),
            RopeConfig::Yarn { factor, .. } => {
                let extra: Vec<f64> = (0..half)
                    .map(|j| 1.0 / theta.powf(2.0 * j as f64 / rot))
                    .collect();
                if factor <= 1.0 {
                    return extra;
                }
                let (low, high) = self.ramp_bounds().unwrap();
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
