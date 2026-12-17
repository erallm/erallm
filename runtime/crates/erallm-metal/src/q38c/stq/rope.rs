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

    pub fn from_runtime(rt: erallm_runtime::RopeConfig) -> Self {
        match rt {
            erallm_runtime::RopeConfig::Default { theta, rot_dim } => {
                RopeConfig::Default { theta, rot_dim }
            }
            erallm_runtime::RopeConfig::Yarn {
                theta,
                rot_dim,
                factor,
                original_max_position_embeddings,
                beta_fast,
                beta_slow,
                mscale,
            } => RopeConfig::Yarn {
                theta,
                rot_dim,
                factor,
                original_max_position_embeddings,
                beta_fast,
                beta_slow,
                mscale,
            },
        }
    }

    fn to_runtime(&self) -> erallm_runtime::RopeConfig {
        match *self {
            RopeConfig::Default { theta, rot_dim } => {
                erallm_runtime::RopeConfig::Default { theta, rot_dim }
            }
            RopeConfig::Yarn {
                theta,
                rot_dim,
                factor,
                original_max_position_embeddings,
                beta_fast,
                beta_slow,
                mscale,
            } => erallm_runtime::RopeConfig::Yarn {
                theta,
                rot_dim,
                factor,
                original_max_position_embeddings,
                beta_fast,
                beta_slow,
                mscale,
            },
        }
    }

    pub fn rot_dim(&self) -> usize {
        self.to_runtime().rot_dim()
    }

    pub fn theta(&self) -> f64 {
        self.to_runtime().theta()
    }

    pub fn mscale(&self) -> f64 {
        self.to_runtime().mscale()
    }

    pub fn is_yarn(&self) -> bool {
        self.to_runtime().is_yarn()
    }

    /// Integer `[low, high]` correction ramp bounds for YaRN (matches HF `truncate=True` / Sushi `[14, 22]`).
    pub fn ramp_bounds(&self) -> Option<(usize, usize)> {
        if let RopeConfig::Yarn {
            theta,
            rot_dim,
            factor,
            original_max_position_embeddings,
            beta_fast,
            beta_slow,
            ..
        } = *self
        {
            if !(factor <= 1.0) && rot_dim / 2 == 0 {
                // Preserve legacy `half - 1` edge (panics on underflow in debug; wraps to
                // `usize::MAX` in release) rather than `erallm_runtime`'s `saturating_sub(1)`.
                let max_high = (rot_dim / 2) - 1;
                let corr = |nrot: f64| {
                    (rot_dim as f64
                        * (original_max_position_embeddings as f64
                            / (nrot * 2.0 * std::f64::consts::PI))
                            .ln())
                        / (2.0 * theta.ln())
                };
                let low = corr(beta_fast).floor().max(0.0) as usize;
                let high = (corr(beta_slow).ceil().max(0.0) as usize).min(max_high);
                return Some((low, high));
            }
        }
        self.to_runtime().ramp_bounds()
    }

    /// Inverse frequencies of length `rot_dim / 2` in f64.
    /// `Default` is bit-identical to `1.0 / theta.powf(2.0 * j / rot_dim)`.
    pub fn inv_freq(&self) -> Vec<f64> {
        if matches!(
            *self,
            RopeConfig::Yarn {
                factor,
                rot_dim,
                ..
            } if !(factor <= 1.0) && rot_dim / 2 == 0
        ) {
            let _ = self.ramp_bounds();
        }
        self.to_runtime().inv_freq()
    }
}
