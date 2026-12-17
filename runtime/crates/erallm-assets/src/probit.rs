//! Shared host option parsing and depth-ramp expansion for opt-in calibrated probit MoE routing.
//!
//! Used by both `erallm-cuda` and `erallm-metal` (default OFF). `BackendLoadSpec::extra` keys
//! [`KEY_SIGMA`], [`KEY_SIGMAS`], and [`KEY_TAU`] override [`ENV_SIGMA`], [`ENV_SIGMAS`], and
//! [`ENV_TAU`] all-or-nothing per call (never cached). Backend-local capability gates and device
//! writers remain in their respective backend crates.

use std::collections::BTreeMap;

/// `extra` key: max `sigma` of the linear depth ramp.
pub const KEY_SIGMA: &str = "probit_sigma";
/// `extra` key: comma-separated per-layer `sigma_l`.
pub const KEY_SIGMAS: &str = "probit_sigmas";
/// `extra` key: soft-boundary half-width `tau` (units of `sigma_l`).
pub const KEY_TAU: &str = "probit_tau";
/// `BackendLoadSpec::extra` keys owned by probit routing.
pub const EXTRA_KEYS: [&str; 3] = [KEY_SIGMA, KEY_SIGMAS, KEY_TAU];
/// Env fallback of [`KEY_SIGMA`].
pub const ENV_SIGMA: &str = "ERALLM_PROBIT_SIGMA";
/// Env fallback of [`KEY_SIGMAS`].
pub const ENV_SIGMAS: &str = "ERALLM_PROBIT_SIGMAS";
/// Env fallback of [`KEY_TAU`].
pub const ENV_TAU: &str = "ERALLM_PROBIT_TAU";
/// Default soft-boundary half-width in units of `sigma_l`.
pub const DEFAULT_TAU: f32 = 1.5;

/// Resolved per-layer probit routing (`sigmas.len() == nl`, every entry finite and `>= 0`, at least one `> 0`).
#[derive(Clone, Debug, PartialEq)]
pub struct ProbitCfg {
    /// Soft-boundary half-width in units of `sigma_l`.
    pub tau: f32,
    /// One `sigma_l` per trunk layer.
    pub sigmas: Vec<f32>,
}

impl ProbitCfg {
    /// `sigma_l` of trunk layer `layer_idx`; `0` (hard top-K + sentinel) outside the trunk (e.g. the MTP layer).
    #[inline]
    pub fn sigma(&self, layer_idx: usize) -> f32 {
        self.sigmas.get(layer_idx).copied().unwrap_or(0.0)
    }

    /// Raw `f32` bits of `sigma_l` for kernel uniforms; `0` outside the trunk (e.g. the MTP layer).
    #[inline]
    pub fn sigma_bits(&self, layer_idx: usize) -> u32 {
        self.sigma(layer_idx).to_bits()
    }
}

/// How `sigma_l` was requested.
#[derive(Clone, Debug, PartialEq)]
pub enum ProbitSigma {
    /// `probit_sigma`: linear depth ramp `max * (0.25 + 0.75 * l / max(1, nl - 1))`.
    Ramp(f32),
    /// `probit_sigmas`: explicit per-layer vector (length checked against `nl` in [`ProbitRequest::resolve`]).
    PerLayer(Vec<f32>),
}

/// Validated but not yet depth-resolved opt-in request.
#[derive(Clone, Debug, PartialEq)]
pub struct ProbitRequest {
    /// Requested `sigma_l` source.
    pub sigma: ProbitSigma,
    /// Soft-boundary half-width in units of `sigma_l`.
    pub tau: f32,
}

fn parse_f32(key: &str, raw: &str) -> Result<f32, String> {
    let v: f32 = raw
        .trim()
        .parse()
        .map_err(|_| format!("{key}: '{raw}' is not a number"))?;
    if v.is_finite() {
        Ok(v)
    } else {
        Err(format!("{key}: '{raw}' is not finite"))
    }
}

impl ProbitRequest {
    /// Parse the opt-in from `extra` (`probit_sigma`, `probit_sigmas`, `probit_tau`). If `extra` holds no probit key the
    /// `ERALLM_PROBIT_*` variables are read through `env` (per call, never cached; an empty variable counts as unset).
    /// `Ok(None)` = probit off. Any malformed or inconsistent combination is an error.
    pub fn parse(
        extra: &BTreeMap<String, String>,
        env: impl Fn(&str) -> Option<String>,
    ) -> Result<Option<Self>, String> {
        let from_extra = EXTRA_KEYS.iter().any(|k| extra.contains_key(*k));
        let get = |key: &str, var: &str| -> Option<String> {
            if from_extra {
                extra.get(key).cloned()
            } else {
                env(var).filter(|v| !v.trim().is_empty())
            }
        };
        let (sigma, sigmas, tau) = (
            get(KEY_SIGMA, ENV_SIGMA),
            get(KEY_SIGMAS, ENV_SIGMAS),
            get(KEY_TAU, ENV_TAU),
        );
        let sigma = match (sigma, sigmas) {
            (None, None) => {
                return match tau {
                    None => Ok(None),
                    Some(_) => Err(format!(
                        "{KEY_TAU} requires {KEY_SIGMA} or {KEY_SIGMAS} (probit routing is off without a sigma)"
                    )),
                }
            }
            (Some(_), Some(_)) => {
                return Err(format!("{KEY_SIGMA} and {KEY_SIGMAS} are mutually exclusive"))
            }
            (Some(s), None) => {
                let v = parse_f32(KEY_SIGMA, &s)?;
                if v <= 0.0 {
                    return Err(format!("{KEY_SIGMA} must be > 0, got '{s}'"));
                }
                ProbitSigma::Ramp(v)
            }
            (None, Some(list)) => {
                let mut v = Vec::new();
                for item in list.split(',') {
                    let x = parse_f32(KEY_SIGMAS, item)?;
                    if x < 0.0 {
                        return Err(format!("{KEY_SIGMAS}: negative sigma '{}'", item.trim()));
                    }
                    v.push(x + 0.0); // -0.0 -> +0.0
                }
                if !v.iter().any(|x| *x > 0.0) {
                    return Err(format!("{KEY_SIGMAS} needs at least one sigma > 0"));
                }
                ProbitSigma::PerLayer(v)
            }
        };
        let tau = match tau {
            None => DEFAULT_TAU,
            Some(t) => {
                let v = parse_f32(KEY_TAU, &t)?;
                if v <= 0.0 {
                    return Err(format!("{KEY_TAU} must be > 0, got '{t}'"));
                }
                v
            }
        };
        Ok(Some(Self { sigma, tau }))
    }

    /// Expand to one `sigma_l` per layer (`nl` = trunk depth).
    pub fn resolve(&self, nl: usize) -> Result<ProbitCfg, String> {
        let sigmas = match &self.sigma {
            ProbitSigma::Ramp(max) => {
                let den = nl.saturating_sub(1).max(1) as f32;
                (0..nl)
                    .map(|l| *max * (0.25 + 0.75 * (l as f32 / den)))
                    .collect()
            }
            ProbitSigma::PerLayer(v) => {
                if v.len() != nl {
                    return Err(format!(
                        "{KEY_SIGMAS} has {} entries, expected one per layer ({nl})",
                        v.len()
                    ));
                }
                v.clone()
            }
        };
        Ok(ProbitCfg {
            tau: self.tau,
            sigmas,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn extra(kv: &[(&str, &str)]) -> BTreeMap<String, String> {
        kv.iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect()
    }

    fn parse(kv: &[(&str, &str)]) -> Result<Option<ProbitRequest>, String> {
        ProbitRequest::parse(&extra(kv), |_| None)
    }

    fn csv(nl: usize, f: impl Fn(usize) -> f32) -> String {
        (0..nl)
            .map(|l| format!("{}", f(l)))
            .collect::<Vec<_>>()
            .join(",")
    }

    #[test]
    fn probit_off_and_depth_ramp_and_tau_default() {
        assert_eq!(parse(&[]).unwrap(), None);
        let r = parse(&[(KEY_SIGMA, "2.0")]).unwrap().unwrap();
        assert_eq!(r.tau, DEFAULT_TAU);
        let p = r.resolve(40).unwrap();
        assert_eq!(p.sigmas.len(), 40);
        assert_eq!(p.sigmas[0], 2.0 * 0.25);
        assert_eq!(p.sigmas[39], 2.0 * (0.25 + 0.75));
        assert!(p.sigmas.windows(2).all(|w| w[0] < w[1]));
        // one-layer model: l / max(1, nl - 1) = 0
        assert_eq!(r.resolve(1).unwrap().sigmas, vec![0.5]);
        assert!(r.resolve(0).unwrap().sigmas.is_empty());
        let t = parse(&[(KEY_SIGMA, " 1 "), (KEY_TAU, "2.25")])
            .unwrap()
            .unwrap();
        assert_eq!(t.tau, 2.25);
    }

    #[test]
    fn probit_sigmas_vector_sawtooth_and_signed_zero() {
        let list = csv(40, |l| if l % 2 == 0 { 0.0 } else { 0.5 + l as f32 });
        let p = parse(&[(KEY_SIGMAS, &list)])
            .unwrap()
            .unwrap()
            .resolve(40)
            .unwrap();
        assert_eq!(
            (p.sigmas[0], p.sigmas[1], p.sigmas.len() * 4),
            (0.0, 1.5, 160)
        );
        // MTP layer (index nl) and beyond stay hard top-K (+0.0)
        assert_eq!((p.sigma(40).to_bits(), p.sigma_bits(40)), (0, 0));
        assert_eq!((p.sigma(1), p.sigma_bits(1)), (1.5, 1.5f32.to_bits()));
        let z = parse(&[(KEY_SIGMAS, "-0.0,1.0")])
            .unwrap()
            .unwrap()
            .resolve(2)
            .unwrap();
        assert_eq!(z.sigma_bits(0), 0);
    }

    #[test]
    fn probit_rejects_malformed_and_inconsistent_options() {
        const CASES: &[(&[(&str, &str)], &str)] = &[
            (&[(KEY_SIGMA, "0")], KEY_SIGMA),
            (&[(KEY_SIGMA, "-1")], KEY_SIGMA),
            (&[(KEY_SIGMA, "nan")], "not finite"),
            (&[(KEY_SIGMA, "inf")], "not finite"),
            (&[(KEY_SIGMA, "abc")], "not a number"),
            (&[(KEY_SIGMA, "")], "not a number"),
            (&[(KEY_SIGMAS, "1.0,-0.5")], "negative"),
            (&[(KEY_SIGMAS, "1.0,NaN")], "not finite"),
            (&[(KEY_SIGMAS, "1.0,inf")], "not finite"),
            (&[(KEY_SIGMAS, "1.0,-inf")], "not finite"),
            (&[(KEY_SIGMAS, "0.0,0.0")], "at least one"),
            (&[(KEY_SIGMAS, "-0.0,0.0")], "at least one"),
            (&[(KEY_SIGMAS, "1.0,,2.0")], "not a number"),
            (&[(KEY_SIGMAS, "")], "not a number"),
            (&[(KEY_TAU, "1.5")], "requires"),
            (&[(KEY_SIGMA, "1.0"), (KEY_TAU, "0")], KEY_TAU),
            (&[(KEY_SIGMA, "1.0"), (KEY_TAU, "-2")], KEY_TAU),
            (&[(KEY_SIGMA, "1.0"), (KEY_TAU, "nan")], "not finite"),
            (&[(KEY_SIGMA, "1.0"), (KEY_TAU, "inf")], "not finite"),
        ];
        for &(kv, needle) in CASES {
            let e = parse(kv).unwrap_err();
            assert!(e.contains(needle), "{kv:?}: '{e}' lacks '{needle}'");
        }
        let ok40 = csv(40, |_| 1.0);
        let e = parse(&[(KEY_SIGMA, "1.0"), (KEY_SIGMAS, &ok40)]).unwrap_err();
        assert!(e.contains("mutually exclusive"), "{e}");
        for n in [39usize, 41] {
            let r = parse(&[(KEY_SIGMAS, &csv(n, |_| 1.0))]).unwrap().unwrap();
            let e = r.resolve(40).unwrap_err();
            assert!(e.contains("expected one per layer (40)"), "{e}");
        }
    }

    #[test]
    fn probit_env_fallback_is_per_call_and_only_without_extra_keys() {
        let env = |k: &str| match k {
            ENV_SIGMA => Some("1.5".to_string()),
            ENV_TAU => Some("2.0".to_string()),
            ENV_SIGMAS => Some("  ".to_string()), // blank == unset
            _ => None,
        };
        let from_env = ProbitRequest::parse(&extra(&[]), env).unwrap().unwrap();
        assert_eq!(
            (from_env.sigma, from_env.tau),
            (ProbitSigma::Ramp(1.5), 2.0)
        );
        // Any explicit probit key in `extra` disables env entirely (never even called).
        let from_extra = ProbitRequest::parse(&extra(&[(KEY_SIGMA, "3")]), |_| {
            panic!("env must not be read when extra carries a probit key")
        })
        .unwrap()
        .unwrap();
        assert_eq!(
            (from_extra.sigma, from_extra.tau),
            (ProbitSigma::Ramp(3.0), DEFAULT_TAU)
        );
        // `probit_tau` alone in `extra` still disables env and is rejected.
        assert!(ProbitRequest::parse(&extra(&[(KEY_TAU, "2")]), env).is_err());
        // Blank `extra` key is still an error, never falls through to env.
        assert!(ProbitRequest::parse(&extra(&[(KEY_SIGMA, "")]), env).is_err());
        // Unrelated `extra` key still allows env fallback; subsequent call can disable probit.
        assert!(ProbitRequest::parse(&extra(&[("other", "1")]), env)
            .unwrap()
            .is_some());
        assert_eq!(ProbitRequest::parse(&extra(&[]), |_| None).unwrap(), None);
        assert!(
            ProbitRequest::parse(&extra(&[]), |k| (k == ENV_SIGMA).then(|| "-2".into())).is_err()
        );
        assert!(
            ProbitRequest::parse(&extra(&[]), |k| (k == ENV_TAU).then(|| "1.0".into())).is_err()
        );
    }
}
