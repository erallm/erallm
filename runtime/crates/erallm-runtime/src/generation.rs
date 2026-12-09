//! Sampling defaults declared by a **Checkpoint**'s optional `generation_config.json`.
//!
//! Clients that omit `temperature` / `top_p` / `top_k` / `min_p` get the values the model
//! publisher recommends (the vLLM behavior) instead of greedy decoding, which Qwen warns
//! against for thinking mode.

use std::path::Path;

use serde_json::Value;

use crate::checkpoint::{read_root_file, GENERATION_CONFIG_FILE};
use crate::error::{Result, RuntimeError};
use crate::types::SamplingParams;

/// Sampling defaults parsed from `generation_config.json` (every field optional).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct GenerationDefaults {
    /// `temperature`.
    pub temperature: Option<f32>,
    /// `top_p`.
    pub top_p: Option<f32>,
    /// `top_k` (`0` = disabled).
    pub top_k: Option<usize>,
    /// `min_p`.
    pub min_p: Option<f32>,
    /// `do_sample`; `false` forces greedy decoding regardless of `temperature`.
    pub do_sample: Option<bool>,
}

fn opt_f32(v: &Value, key: &str) -> Result<Option<f32>> {
    match v.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(x) => {
            let f = x
                .as_f64()
                .filter(|f| f.is_finite())
                .ok_or_else(|| bad(key, x))?;
            Ok(Some(f as f32))
        }
    }
}

fn bad(key: &str, x: &Value) -> RuntimeError {
    RuntimeError::Format(format!("{GENERATION_CONFIG_FILE}: invalid {key} {x}"))
}

impl GenerationDefaults {
    /// Parse the sampling keys of a `generation_config.json` document fail-closed.
    pub fn from_json(v: &Value) -> Result<Self> {
        let top_k = match v.get("top_k") {
            None | Some(Value::Null) => None,
            Some(x) => Some(
                x.as_u64()
                    .and_then(|k| usize::try_from(k).ok())
                    .ok_or_else(|| bad("top_k", x))?,
            ),
        };
        let do_sample = match v.get("do_sample") {
            None | Some(Value::Null) => None,
            Some(Value::Bool(b)) => Some(*b),
            Some(x) => return Err(bad("do_sample", x)),
        };
        let out = Self {
            temperature: opt_f32(v, "temperature")?,
            top_p: opt_f32(v, "top_p")?,
            top_k,
            min_p: opt_f32(v, "min_p")?,
            do_sample,
        };
        // Reject values the sampler would refuse, so a bad file fails at startup, not per request.
        out.apply_to(&mut SamplingParams::default()).validate()?;
        Ok(out)
    }

    /// Read `generation_config.json` from a **Checkpoint** directory (absent file = no defaults;
    /// a symlinked file is rejected).
    pub fn read(dir: &Path) -> Result<Self> {
        let Some(bytes) = read_root_file(dir, GENERATION_CONFIG_FILE)? else {
            return Ok(Self::default());
        };
        let v: Value = serde_json::from_slice(&bytes).map_err(|e| {
            RuntimeError::Format(format!("{GENERATION_CONFIG_FILE}: invalid JSON: {e}"))
        })?;
        Self::from_json(&v)
    }

    /// Overwrite the sampling fields of `params` with every declared default and return it.
    pub fn apply_to<'a>(&self, params: &'a mut SamplingParams) -> &'a mut SamplingParams {
        if let Some(t) = self.temperature {
            params.temperature = t;
        }
        if self.do_sample == Some(false) {
            params.temperature = 0.0;
        }
        if let Some(p) = self.top_p {
            params.top_p = p;
        }
        if let Some(k) = self.top_k {
            params.top_k = k;
        }
        if let Some(m) = self.min_p {
            params.min_p = m;
        }
        params
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parses_and_applies_qwen_defaults() {
        let d = GenerationDefaults::from_json(&json!({
            "temperature": 1.0, "top_k": 20, "top_p": 0.95, "do_sample": true,
            "eos_token_id": [1, 2]
        }))
        .unwrap();
        let mut p = SamplingParams::default();
        d.apply_to(&mut p);
        assert_eq!(
            (p.temperature, p.top_p, p.top_k, p.min_p),
            (1.0, 0.95, 20, 0.0)
        );
    }

    #[test]
    fn do_sample_false_forces_greedy_and_bad_values_fail() {
        let d = GenerationDefaults::from_json(&json!({"temperature": 0.7, "do_sample": false}))
            .unwrap();
        assert_eq!(d.apply_to(&mut SamplingParams::default()).temperature, 0.0);
        for bad in [
            json!({"top_k": -1}),
            json!({"top_k": 1.5}),
            json!({"top_p": "x"}),
            json!({"min_p": 2.0}),
            json!({"do_sample": 1}),
        ] {
            assert!(GenerationDefaults::from_json(&bad).is_err(), "{bad}");
        }
        assert_eq!(
            GenerationDefaults::from_json(&json!({})).unwrap(),
            GenerationDefaults::default()
        );
    }

    #[test]
    fn read_absent_file_is_default() {
        let dir = crate::fixtures::scratch_dir("gen_defaults_absent");
        assert_eq!(
            GenerationDefaults::read(&dir).unwrap(),
            GenerationDefaults::default()
        );
        std::fs::write(dir.join(GENERATION_CONFIG_FILE), br#"{"top_k": 7}"#).unwrap();
        assert_eq!(GenerationDefaults::read(&dir).unwrap().top_k, Some(7));
        crate::fixtures::cleanup(&dir);
    }
}
