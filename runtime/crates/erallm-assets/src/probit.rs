//! Shared host option parsing, depth-ramp expansion, store-gate presence checks, and `f32`
//! reference math for opt-in calibrated probit MoE routing.
//!
//! Used by both `erallm-cuda` and `erallm-metal` (default OFF). `BackendLoadSpec::extra` keys
//! [`KEY_SIGMA`], [`KEY_SIGMAS`], and [`KEY_TAU`] override [`ENV_SIGMA`], [`ENV_SIGMAS`], and
//! [`ENV_TAU`] all-or-nothing per call (never cached). Backend-local capability limits, weight
//! rounding contracts, and device writers remain in their respective backend crates.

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
/// Base (hard) top-K supported by the probit router; runtime top-K is `BASE_TOPK + 1`.
pub const BASE_TOPK: usize = 8;
/// Default trunk decoder layer tensor prefix (`{TRUNK_LAYER_PREFIX}{l}.`).
pub const TRUNK_LAYER_PREFIX: &str = "language_model.model.layers.";
/// Default MTP layer-0 tensor prefix.
pub const MTP_LAYER_PREFIX: &str = "language_model.mtp.layers.0.";
/// Relative suffix of the MoE router weight tensor within a layer prefix.
pub const ROUTER_GATE_WEIGHT_SUFFIX: &str = "mlp.gate.weight";
/// Relative suffixes identifying STQ routed MoE gate experts (grouped `.g0` or bare) within a layer prefix.
pub const STQ_MOE_GATE_TRELLIS_SUFFIXES: [&str; 2] = [
    "mlp.switch_mlp.gate_proj.g0.trellis",
    "mlp.switch_mlp.gate_proj.trellis",
];
/// Relative suffixes within an MTP layer prefix that require the probit STQ / BF16-router gate to run.
///
/// Covers the router weight plus both bare (`.trellis`) and grouped (`.g0.trellis`) routed-expert
/// gate layouts so CUDA and Metal apply identical MTP presence detection.
pub const MTP_PRESENCE_SUFFIXES: [&str; 3] = [
    ROUTER_GATE_WEIGHT_SUFFIX,
    STQ_MOE_GATE_TRELLIS_SUFFIXES[1],
    STQ_MOE_GATE_TRELLIS_SUFFIXES[0],
];
/// Canonical Abramowitz-Stegun 7.1.26 decimal literals shared by CUDA and Metal `stq_probit_erf_pos`,
/// paired with their shortest exact `f32` values.
pub const ERF_POS_AS_LITERALS: [(&str, f32); 6] = [
    ("0.3275911f", 0.327_591_1f32),
    ("1.061405429f", 1.061_405_4f32),
    ("1.453152027f", 1.453_152_1f32),
    ("1.421413741f", 1.421_413_8f32),
    ("0.284496736f", 0.284_496_72f32),
    ("0.254829592f", 0.254_829_6f32),
];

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

/// Returns `true` when `layer_prefix` contains STQ routed MoE gate experts (grouped `.g0` or bare).
pub fn has_stq_moe_experts(layer_prefix: &str, has_tensor: impl Fn(&str) -> bool) -> bool {
    STQ_MOE_GATE_TRELLIS_SUFFIXES
        .iter()
        .any(|suffix| has_tensor(&format!("{layer_prefix}{suffix}")))
}

/// Returns `true` when the optional MTP layer at `mtp_layer_prefix` must be checked by the probit store gate.
///
/// Triggers on the router weight (`mlp.gate.weight`) or either STQ routed-expert gate layout
/// (bare `.trellis` or grouped `.g0.trellis`), keeping grouped and bare MTP layouts consistent.
pub fn has_mtp_probit_layer(mtp_layer_prefix: &str, has_tensor: impl Fn(&str) -> bool) -> bool {
    MTP_PRESENCE_SUFFIXES
        .iter()
        .any(|suffix| has_tensor(&format!("{mtp_layer_prefix}{suffix}")))
}

/// Validate that every trunk layer `0..nl` and the optional MTP layer (when [`has_mtp_probit_layer`]
/// is `true`) have STQ routed MoE experts (grouped `.g0` or bare) and a raw `BF16` router weight.
pub fn check_stq_moe_store(
    has_tensor: impl Fn(&str) -> bool,
    tensor_dtype: impl Fn(&str) -> Option<String>,
    trunk_prefix: &str,
    mtp_layer_prefix: &str,
    nl: usize,
) -> Result<(), String> {
    let check_layer = |p: &str| -> Result<(), String> {
        if !has_stq_moe_experts(p, &has_tensor) {
            return Err(format!("probit routing: {p}mlp experts are not STQ"));
        }
        let gate = format!("{p}{ROUTER_GATE_WEIGHT_SUFFIX}");
        if tensor_dtype(&gate).as_deref() != Some("BF16") {
            return Err(format!("probit routing: {gate} is not a BF16 router"));
        }
        Ok(())
    };
    for l in 0..nl {
        check_layer(&format!("{trunk_prefix}{l}."))?;
    }
    if has_mtp_probit_layer(mtp_layer_prefix, &has_tensor) {
        check_layer(mtp_layer_prefix)?;
    }
    Ok(())
}

/// Returns `true` when router-logit gap `delta` falls strictly inside the soft-boundary probit band.
#[inline]
pub fn is_in_band(delta: f32, sigma_l: f32, tau: f32) -> bool {
    sigma_l > 0.0 && delta < tau * sigma_l
}

/// Host reference of the device `stq_probit_erf_pos` (Abramowitz-Stegun 7.1.26, `x >= 0`), same `f32` op order.
#[inline]
pub fn erf_pos_as(x: f32) -> f32 {
    let t = 1.0f32 / (1.0f32 + 0.327_591_1f32 * x);
    let poly = (((((1.061_405_4f32 * t - 1.453_152_1f32) * t) + 1.421_413_8f32) * t
        - 0.284_496_72f32)
        * t
        + 0.254_829_6f32)
        * t;
    1.0f32 - poly * (-x * x).exp()
}

/// Host reference of `probit_q`: `q = 0.5 * (1 + erf(delta / (2 * sigma_l)))` for `sigma_l > 0`, `delta >= 0`.
#[inline]
pub fn probit_q(delta: f32, sigma_l: f32) -> f32 {
    0.5f32 * (1.0f32 + erf_pos_as(delta / (2.0f32 * sigma_l)))
}

/// Unrounded `f32` in-band probit blend weights for `BASE_TOPK + 1` selected slots, matching the
/// shared op order of CUDA `probit::probit_write` and Metal `stq_probit_write` prior to backend rounding.
///
/// Caller guarantees [`is_in_band`] is `true` and `smk == pk[..BASE_TOPK].iter().copied().sum::<f32>()`.
pub fn blend_in_band_f32(
    pk: &[f32; BASE_TOPK + 1],
    smk: f32,
    delta: f32,
    sigma_l: f32,
) -> [f32; BASE_TOPK + 1] {
    let k = BASE_TOPK;
    let q = probit_q(delta, sigma_l);
    let sm1 = smk - pk[k - 1] + pk[k];
    let c_sh =
        (if smk > 0.0 { q / smk } else { 0.0 }) + (if sm1 > 0.0 { (1.0 - q) / sm1 } else { 0.0 });
    let mut out = [0.0f32; BASE_TOPK + 1];
    for i in 0..(k - 1) {
        out[i] = pk[i] * c_sh;
    }
    out[k - 1] = if smk > 0.0 { q * pk[k - 1] / smk } else { 0.0 };
    out[k] = if sm1 > 0.0 {
        (1.0 - q) * pk[k] / sm1
    } else {
        0.0
    };
    out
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

    fn valid_trunk(nl: usize) -> BTreeMap<String, String> {
        let mut t = BTreeMap::new();
        for l in 0..nl {
            let p = format!("{TRUNK_LAYER_PREFIX}{l}.");
            t.insert(
                format!("{p}{}", STQ_MOE_GATE_TRELLIS_SUFFIXES[0]),
                "U16".into(),
            );
            t.insert(format!("{p}{ROUTER_GATE_WEIGHT_SUFFIX}"), "BF16".into());
        }
        t
    }

    type TensorEntry = (&'static str, &'static str);

    struct MtpStoreCase {
        name: &'static str,
        mtp_entries: &'static [TensorEntry],
        want_present: bool,
        want_stq: bool,
        want_err: Option<&'static str>,
    }

    const MTP_STORE_CASES: &[MtpStoreCase] = &[
        MtpStoreCase {
            name: "absent_mtp",
            mtp_entries: &[],
            want_present: false,
            want_stq: false,
            want_err: None,
        },
        MtpStoreCase {
            name: "unrelated_mtp_tensor",
            mtp_entries: &[("self_attn.q_proj.trellis", "U16")],
            want_present: false,
            want_stq: false,
            want_err: None,
        },
        MtpStoreCase {
            name: "grouped_mtp_bf16_router",
            mtp_entries: &[
                ("mlp.switch_mlp.gate_proj.g0.trellis", "U16"),
                ("mlp.gate.weight", "BF16"),
            ],
            want_present: true,
            want_stq: true,
            want_err: None,
        },
        MtpStoreCase {
            name: "grouped_mtp_missing_router",
            mtp_entries: &[("mlp.switch_mlp.gate_proj.g0.trellis", "U16")],
            want_present: true,
            want_stq: true,
            want_err: Some("BF16"),
        },
        MtpStoreCase {
            name: "grouped_mtp_u32_router",
            mtp_entries: &[
                ("mlp.switch_mlp.gate_proj.g0.trellis", "U16"),
                ("mlp.gate.weight", "U32"),
            ],
            want_present: true,
            want_stq: true,
            want_err: Some("BF16"),
        },
        MtpStoreCase {
            name: "grouped_mtp_f16_router",
            mtp_entries: &[
                ("mlp.switch_mlp.gate_proj.g0.trellis", "U16"),
                ("mlp.gate.weight", "F16"),
            ],
            want_present: true,
            want_stq: true,
            want_err: Some("BF16"),
        },
        MtpStoreCase {
            name: "bare_mtp_bf16_router",
            mtp_entries: &[
                ("mlp.switch_mlp.gate_proj.trellis", "U16"),
                ("mlp.gate.weight", "BF16"),
            ],
            want_present: true,
            want_stq: true,
            want_err: None,
        },
        MtpStoreCase {
            name: "bare_mtp_missing_router",
            mtp_entries: &[("mlp.switch_mlp.gate_proj.trellis", "U16")],
            want_present: true,
            want_stq: true,
            want_err: Some("BF16"),
        },
        MtpStoreCase {
            name: "bare_mtp_u32_router",
            mtp_entries: &[
                ("mlp.switch_mlp.gate_proj.trellis", "U16"),
                ("mlp.gate.weight", "U32"),
            ],
            want_present: true,
            want_stq: true,
            want_err: Some("BF16"),
        },
        MtpStoreCase {
            name: "router_only_no_stq",
            mtp_entries: &[("mlp.gate.weight", "BF16")],
            want_present: true,
            want_stq: false,
            want_err: Some("not STQ"),
        },
        MtpStoreCase {
            name: "affine_mtp_bf16_router",
            mtp_entries: &[
                ("mlp.switch_mlp.gate_proj.weight", "U32"),
                ("mlp.gate.weight", "BF16"),
            ],
            want_present: true,
            want_stq: false,
            want_err: Some("not STQ"),
        },
    ];

    #[test]
    fn probit_mtp_presence_and_store_gate_table() {
        for &MtpStoreCase {
            name,
            mtp_entries,
            want_present,
            want_stq,
            want_err,
        } in MTP_STORE_CASES
        {
            let mut t = valid_trunk(2);
            for &(suffix, dtype) in mtp_entries {
                t.insert(format!("{MTP_LAYER_PREFIX}{suffix}"), dtype.into());
            }
            assert_eq!(
                has_mtp_probit_layer(MTP_LAYER_PREFIX, |k| t.contains_key(k)),
                want_present,
                "{name}: presence mismatch"
            );
            assert_eq!(
                has_stq_moe_experts(MTP_LAYER_PREFIX, |k| t.contains_key(k)),
                want_stq,
                "{name}: stq expert mismatch"
            );
            let res = check_stq_moe_store(
                |k| t.contains_key(k),
                |k| t.get(k).cloned(),
                TRUNK_LAYER_PREFIX,
                MTP_LAYER_PREFIX,
                2,
            );
            match want_err {
                None => assert_eq!(res, Ok(()), "{name}: expected Ok"),
                Some(needle) => {
                    let err = res.expect_err(name);
                    assert!(
                        err.contains("mtp") && err.contains(needle),
                        "{name}: '{err}' lacks 'mtp' and '{needle}'"
                    );
                }
            }
        }
        // Every individual MTP presence suffix triggers detection.
        for suffix in MTP_PRESENCE_SUFFIXES {
            let key = format!("{MTP_LAYER_PREFIX}{suffix}");
            assert!(has_mtp_probit_layer(MTP_LAYER_PREFIX, |k| k == key));
        }
        // Trunk failures still fire before optional MTP.
        let mut no_stq_trunk = valid_trunk(2);
        no_stq_trunk.remove(&format!(
            "{TRUNK_LAYER_PREFIX}1.{}",
            STQ_MOE_GATE_TRELLIS_SUFFIXES[0]
        ));
        let err = check_stq_moe_store(
            |k| no_stq_trunk.contains_key(k),
            |k| no_stq_trunk.get(k).cloned(),
            TRUNK_LAYER_PREFIX,
            MTP_LAYER_PREFIX,
            2,
        )
        .unwrap_err();
        assert!(err.contains("not STQ"), "{err}");
    }

    #[test]
    fn probit_math_helpers_and_boundary_vectors() {
        for (lit, val) in ERF_POS_AS_LITERALS {
            let parsed: f32 = lit.trim_end_matches('f').parse().unwrap();
            assert_eq!(parsed.to_bits(), val.to_bits(), "{lit}");
        }
        for (u, want) in [
            (0.0f32, 0.5f64),
            (1.0, 0.760_249_938_906_523_3),
            (1.5, 0.855_577_816_826_757_6),
        ] {
            let q = probit_q(u * 0.5, 0.5);
            assert!((f64::from(q) - want).abs() <= 2.5e-7, "u={u}: q={q}");
        }
        assert_eq!(probit_q(0.0, 1.0), 0.5);
        assert_eq!(probit_q(9.0, 1.0), 1.0);

        let just_below_tau = f32::from_bits(1.5f32.to_bits() - 1);
        for (delta, sigma, tau, want) in [
            (0.0f32, 1.0f32, 1.5f32, true),
            (just_below_tau, 1.0, 1.5, true),
            (1.5, 1.0, 1.5, false),
            (1.5, 0.5, 3.0, false),
            (2.0, 1.0, 1.5, false),
            (0.0, 0.0, 1.5, false),
            (0.0, -0.0, 1.5, false),
            (0.5, 0.0, 1.5, false),
            (0.0, -1.0, 1.5, false),
        ] {
            assert_eq!(
                is_in_band(delta, sigma, tau),
                want,
                "delta={delta} sigma={sigma} tau={tau}"
            );
        }

        // Tie (delta == 0, q == 0.5): equal probabilities in slots 7 and 8 split symmetrically.
        let tie_pk = [0.25, 0.15, 0.12, 0.10, 0.08, 0.07, 0.06, 0.05, 0.05];
        let tie_smk: f32 = tie_pk[..BASE_TOPK].iter().copied().sum();
        let tie_w = blend_in_band_f32(&tie_pk, tie_smk, 0.0, 1.0);
        assert_eq!(tie_w[7].to_bits(), tie_w[8].to_bits());
        assert!((tie_w.iter().sum::<f32>() - 1.0).abs() <= 1e-6);

        // Exact BF16 half-ULP tie (2^-134) remains strictly positive in unrounded f32.
        let mut sub_pk = [0.0f32; BASE_TOPK + 1];
        sub_pk[0] = 1.0;
        sub_pk[7] = f32::from_bits(0x0001_0000);
        sub_pk[8] = f32::from_bits(0x0001_0000);
        let sub_w = blend_in_band_f32(&sub_pk, 1.0, 0.0, 1.0);
        assert_eq!(sub_w[8].to_bits(), 0x0000_8000);
        assert_eq!(crate::f32_to_bf16_u16(sub_w[8]), 0);

        // Saturated q == 1.0 and zero pk[8] both yield exact 0.0 in slot 8.
        let sat_w = blend_in_band_f32(&tie_pk, tie_smk, 9.0, 1.0);
        assert_eq!(sat_w[8].to_bits(), 0);
        let mut zero_p9 = tie_pk;
        zero_p9[8] = 0.0;
        assert_eq!(
            blend_in_band_f32(&zero_p9, tie_smk, 0.5, 1.0)[8].to_bits(),
            0
        );
    }
}
