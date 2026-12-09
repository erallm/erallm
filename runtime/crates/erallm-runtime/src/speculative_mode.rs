//! Public **Speculative Decoding** mode (`--speculative`) and its single resolution rule, shared by
//! every Backend so the same flag means the same thing on CUDA and Metal.

use std::fmt;
use std::str::FromStr;

use crate::checkpoint::CheckpointConfig;
use crate::engine::config::{SpecEnvConfig, SpecWidthPolicy};
use crate::error::{Result, RuntimeError};

/// Largest accepted `--num-speculative-tokens` (verify width `n + 1 <= 6`).
pub const MAX_SPECULATIVE_TOKENS: usize = 5;

/// Requested speculative decoding mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SpeculativeMode {
    /// MTP when the **Checkpoint** has an MTP head and the Backend supports it, plus prompt lookup.
    #[default]
    Auto,
    /// No speculative decoding.
    Off,
    /// MTP head drafts only (error when unavailable).
    Mtp,
    /// Prompt-lookup drafts only.
    Pld,
    /// MTP head plus prompt lookup (error when MTP is unavailable).
    MtpPld,
}

impl SpeculativeMode {
    /// Every accepted spelling, in help order.
    pub const NAMES: [&'static str; 5] = ["auto", "off", "mtp", "pld", "mtp+pld"];

    /// Canonical spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Off => "off",
            Self::Mtp => "mtp",
            Self::Pld => "pld",
            Self::MtpPld => "mtp+pld",
        }
    }
}

impl fmt::Display for SpeculativeMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for SpeculativeMode {
    type Err = RuntimeError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "off" => Ok(Self::Off),
            "mtp" => Ok(Self::Mtp),
            "pld" => Ok(Self::Pld),
            "mtp+pld" => Ok(Self::MtpPld),
            other => Err(RuntimeError::Config(format!(
                "invalid --speculative '{other}' (expected one of {})",
                Self::NAMES.join(", ")
            ))),
        }
    }
}

/// Parse `--num-speculative-tokens`: `auto` = `None`, else `1..=`[`MAX_SPECULATIVE_TOKENS`].
pub fn parse_num_speculative_tokens(s: &str) -> Result<Option<usize>> {
    let t = s.trim();
    if t.eq_ignore_ascii_case("auto") {
        return Ok(None);
    }
    match t.parse::<usize>() {
        Ok(n) if (1..=MAX_SPECULATIVE_TOKENS).contains(&n) => Ok(Some(n)),
        _ => Err(RuntimeError::Config(format!(
            "invalid --num-speculative-tokens '{t}' (expected auto or 1..={MAX_SPECULATIVE_TOKENS})"
        ))),
    }
}

/// Whether a Backend can run the MTP head for this load.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum MtpAvailability {
    /// The **Checkpoint** has an MTP head and the Backend can run it.
    Available,
    /// The **Checkpoint** has no MTP head.
    NoHead,
    /// The Backend cannot run MTP under the current configuration (reason).
    Unsupported(String),
}

/// Tensor-name prefix of the optional MTP head in a **Manifest**.
pub const MTP_TENSOR_PREFIX: &str = "language_model.mtp.";

impl MtpAvailability {
    /// Availability declared by the **Manifest**: `Available` iff an MTP head tensor is present.
    pub fn from_checkpoint(checkpoint: &CheckpointConfig) -> Self {
        let has_head = checkpoint
            .manifest()
            .tensors
            .keys()
            .any(|k| k.starts_with(MTP_TENSOR_PREFIX));
        if has_head {
            Self::Available
        } else {
            Self::NoHead
        }
    }

    fn reason(&self) -> String {
        match self {
            Self::Available => String::new(),
            Self::NoHead => "the checkpoint has no MTP head".into(),
            Self::Unsupported(r) => r.clone(),
        }
    }
}

/// The effective speculative configuration a Backend runs with.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct ResolvedSpeculativeConfig {
    /// Mode the user asked for.
    pub requested: SpeculativeMode,
    /// Mode actually in effect (`Off`, `Mtp`, `Pld`, or `MtpPld`; never `Auto`).
    pub effective: SpeculativeMode,
    /// Load and draft with the MTP head.
    pub load_mtp: bool,
    /// Speculative environment knobs with prompt lookup and verify width resolved.
    pub env_cfg: SpecEnvConfig,
    /// One-line notice when `auto` degraded (logged at startup).
    pub notice: Option<String>,
}

impl ResolvedSpeculativeConfig {
    /// One startup log line naming the effective mode.
    pub fn log_line(&self, backend: &str) -> String {
        let mut s = format!(
            "{backend}: speculative decoding = {} (requested {})",
            self.effective, self.requested
        );
        if let Some(n) = &self.notice {
            s.push_str("; ");
            s.push_str(n);
        }
        s
    }

    /// Reconcile the pre-load decision with what the Backend actually loaded. When MTP was wanted
    /// but did not load (`reason` says why), explicit `mtp` / `mtp+pld` fail and `auto` degrades
    /// to prompt lookup or off with a notice.
    pub fn reconcile_mtp_loaded(mut self, mtp_loaded: bool, reason: &str) -> Result<Self> {
        if !self.load_mtp || mtp_loaded {
            return Ok(self);
        }
        if matches!(
            self.requested,
            SpeculativeMode::Mtp | SpeculativeMode::MtpPld
        ) {
            return Err(RuntimeError::Config(format!(
                "--speculative {} requested but {reason}",
                self.requested
            )));
        }
        self.load_mtp = false;
        self.effective = if self.env_cfg.enable_pld {
            SpeculativeMode::Pld
        } else {
            SpeculativeMode::Off
        };
        if self.effective == SpeculativeMode::Off {
            self.env_cfg.width_policy = SpecWidthPolicy::Fixed(1);
        }
        self.notice = Some(format!("auto: MTP disabled because {reason}"));
        Ok(self)
    }
}

/// Resolve `requested` against MTP availability and the parsed environment knobs.
///
/// `auto` uses MTP when available (otherwise logs why and continues with prompt lookup, which
/// still honors the `*_PLD` dev knob); explicit `mtp` / `mtp+pld` fail when MTP is unavailable.
/// `num_tokens` (`Some(n)`) fixes the verify width at `n + 1`; `None` keeps the environment policy.
pub fn resolve_speculative(
    requested: SpeculativeMode,
    num_tokens: Option<usize>,
    mtp: &MtpAvailability,
    mut env_cfg: SpecEnvConfig,
) -> Result<ResolvedSpeculativeConfig> {
    if let Some(n) = num_tokens {
        if !(1..=MAX_SPECULATIVE_TOKENS).contains(&n) {
            return Err(RuntimeError::Config(format!(
                "num_speculative_tokens {n} out of range 1..={MAX_SPECULATIVE_TOKENS}"
            )));
        }
    }
    let available = *mtp == MtpAvailability::Available;
    let mut notice = None;
    let (load_mtp, use_pld) = match requested {
        SpeculativeMode::Off => (false, false),
        SpeculativeMode::Pld => (false, true),
        SpeculativeMode::Mtp | SpeculativeMode::MtpPld => {
            if !available {
                return Err(RuntimeError::Config(format!(
                    "--speculative {requested} requested but {}",
                    mtp.reason()
                )));
            }
            (true, requested == SpeculativeMode::MtpPld)
        }
        SpeculativeMode::Auto => {
            if !available {
                notice = Some(format!("auto: MTP disabled because {}", mtp.reason()));
            }
            (available, env_cfg.enable_pld)
        }
    };
    env_cfg.enable_pld = use_pld;
    env_cfg.enable_pld_first &= use_pld;
    let effective = match (load_mtp, use_pld) {
        (true, true) => SpeculativeMode::MtpPld,
        (true, false) => SpeculativeMode::Mtp,
        (false, true) => SpeculativeMode::Pld,
        (false, false) => SpeculativeMode::Off,
    };
    env_cfg.width_policy = match (effective, num_tokens) {
        (SpeculativeMode::Off, _) => SpecWidthPolicy::Fixed(1),
        (_, Some(n)) => SpecWidthPolicy::Fixed(n + 1),
        (_, None) => env_cfg.width_policy,
    };
    Ok(ResolvedSpeculativeConfig {
        requested,
        effective,
        load_mtp,
        env_cfg,
        notice,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::config::{CUDA_SPEC_ENV_NAMES, METAL_SPEC_ENV_NAMES};

    fn defaults() -> (SpecEnvConfig, SpecEnvConfig) {
        (
            SpecEnvConfig::from_lookup(&CUDA_SPEC_ENV_NAMES, |_| None).unwrap(),
            SpecEnvConfig::from_lookup(&METAL_SPEC_ENV_NAMES, |_| None).unwrap(),
        )
    }

    /// The user-visible outcome of a resolution (backend tuning such as SOTA PLD excluded).
    fn outcome(r: &ResolvedSpeculativeConfig) -> (SpeculativeMode, bool, bool, SpecWidthPolicy) {
        (
            r.effective,
            r.load_mtp,
            r.env_cfg.enable_pld,
            r.env_cfg.width_policy,
        )
    }

    #[test]
    fn every_mode_resolves_identically_on_cuda_and_metal() {
        let (cuda, metal) = defaults();
        let avail = [
            MtpAvailability::Available,
            MtpAvailability::NoHead,
            MtpAvailability::Unsupported("x".into()),
        ];
        for name in SpeculativeMode::NAMES {
            let mode: SpeculativeMode = name.parse().unwrap();
            assert_eq!(mode.as_str(), name);
            for a in &avail {
                for n in [None, Some(1), Some(MAX_SPECULATIVE_TOKENS)] {
                    let c = resolve_speculative(mode, n, a, cuda.clone());
                    let m = resolve_speculative(mode, n, a, metal.clone());
                    match (c, m) {
                        (Ok(c), Ok(m)) => {
                            assert_eq!(outcome(&c), outcome(&m), "{name} {a:?} {n:?}");
                            for loaded in [false, true] {
                                let c2 = c.clone().reconcile_mtp_loaded(loaded, "r");
                                let m2 = m.clone().reconcile_mtp_loaded(loaded, "r");
                                assert_eq!(
                                    c2.as_ref().map(outcome).ok(),
                                    m2.as_ref().map(outcome).ok(),
                                    "{name} {a:?} {n:?} loaded={loaded}"
                                );
                            }
                        }
                        (Err(_), Err(_)) => {}
                        (c, m) => panic!("{name} {a:?} {n:?}: cuda {c:?} vs metal {m:?}"),
                    }
                }
            }
        }
    }

    #[test]
    fn resolution_table() {
        let (env, _) = defaults();
        let ok = |m, a: &MtpAvailability| resolve_speculative(m, None, a, env.clone()).unwrap();
        let av = MtpAvailability::Available;
        let no = MtpAvailability::NoHead;

        let off = ok(SpeculativeMode::Off, &av);
        assert_eq!(off.effective, SpeculativeMode::Off);
        assert!(!off.load_mtp && !off.env_cfg.enable_pld && !off.env_cfg.enable_pld_first);
        assert_eq!(off.env_cfg.width_policy, SpecWidthPolicy::Fixed(1));

        let pld = ok(SpeculativeMode::Pld, &av);
        assert_eq!((pld.effective, pld.load_mtp), (SpeculativeMode::Pld, false));
        assert!(pld.env_cfg.enable_pld);

        let mtp = ok(SpeculativeMode::Mtp, &av);
        assert_eq!((mtp.effective, mtp.load_mtp), (SpeculativeMode::Mtp, true));
        assert!(!mtp.env_cfg.enable_pld);

        let both = ok(SpeculativeMode::MtpPld, &av);
        assert_eq!(both.effective, SpeculativeMode::MtpPld);

        for m in [SpeculativeMode::Mtp, SpeculativeMode::MtpPld] {
            let err = resolve_speculative(m, None, &no, env.clone()).unwrap_err();
            assert!(err.to_string().contains("no MTP head"), "{err}");
        }

        let auto = ok(SpeculativeMode::Auto, &no);
        assert!(!auto.load_mtp);
        // Documented in `erallm --help`: auto without an MTP head is prompt lookup.
        assert_eq!(auto.effective, SpeculativeMode::Pld);
        let (_, metal) = defaults();
        let metal_auto = resolve_speculative(SpeculativeMode::Auto, None, &no, metal).unwrap();
        assert_eq!(metal_auto.effective, SpeculativeMode::Pld);
        assert!(auto.notice.as_deref().unwrap().contains("no MTP head"));
        assert!(auto.log_line("cuda").contains("requested auto"));
        let auto = ok(SpeculativeMode::Auto, &av);
        assert!(auto.load_mtp && auto.notice.is_none());

        let fixed = resolve_speculative(SpeculativeMode::Mtp, Some(3), &av, env.clone()).unwrap();
        assert_eq!(fixed.env_cfg.width_policy, SpecWidthPolicy::Fixed(4));
        assert!(resolve_speculative(SpeculativeMode::Mtp, Some(6), &av, env.clone()).is_err());

        // A dropped MTP head fails explicit requests and degrades auto.
        let err = mtp
            .clone()
            .reconcile_mtp_loaded(false, "kernel")
            .unwrap_err();
        assert!(err.to_string().contains("kernel"), "{err}");
        let degraded = auto.reconcile_mtp_loaded(false, "kernel").unwrap();
        assert!(!degraded.load_mtp);
        assert_ne!(degraded.effective, SpeculativeMode::Mtp);
        assert!(degraded.notice.unwrap().contains("kernel"));
        assert_eq!(mtp.clone().reconcile_mtp_loaded(true, "k").unwrap(), mtp);
    }

    #[test]
    fn parse_spellings() {
        assert_eq!(
            " MTP+PLD ".parse::<SpeculativeMode>().unwrap(),
            SpeculativeMode::MtpPld
        );
        assert!("true".parse::<SpeculativeMode>().is_err());
        assert_eq!(parse_num_speculative_tokens("auto").unwrap(), None);
        assert_eq!(parse_num_speculative_tokens("5").unwrap(), Some(5));
        assert!(parse_num_speculative_tokens("0").is_err());
        assert!(parse_num_speculative_tokens("6").is_err());
    }
}
