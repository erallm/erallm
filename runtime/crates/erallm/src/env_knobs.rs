//! Startup warning for unstable developer environment knobs.
//!
//! Only the allowlisted `ERALLM_*` variables are a supported interface; every other `ERALLM_*`,
//! `Q38_*`, `PGEMV_*`, or `METAL_OPEN_LOCK` variable is a dev-only knob that can change
//! behavior or performance and may be renamed or removed without notice.

/// Supported `ERALLM_*` variables (no warning; mirrors `README.md`).
pub const SUPPORTED_ENV: [&str; 5] = [
    "ERALLM_API_KEY",
    "ERALLM_CUDA_LIB_DIR",
    "ERALLM_QUANT_SITE",
    "ERALLM_PYTHON",
    "ERALLM_TEST_ASSETS",
];

/// Whether `name` is an unstable dev knob.
pub fn is_unstable_knob(name: &str) -> bool {
    if SUPPORTED_ENV.contains(&name) {
        return false;
    }
    name.starts_with("ERALLM_")
        || name.starts_with("Q38_")
        || name.starts_with("PGEMV_")
        || name == "METAL_OPEN_LOCK"
}

/// One warning line per unstable knob in `names`, sorted.
pub fn knob_warnings<I, S>(names: I) -> Vec<String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut found: Vec<String> = names
        .into_iter()
        .filter(|n| is_unstable_knob(n.as_ref()))
        .map(|n| n.as_ref().to_string())
        .collect();
    found.sort();
    found
        .into_iter()
        .map(|n| format!("warning: unstable dev knob {n} is set"))
        .collect()
}

/// Print the warnings for the current process environment to stderr.
pub fn warn_unstable_env() {
    let names = std::env::vars_os().filter_map(|(k, _)| k.into_string().ok());
    for line in knob_warnings(names) {
        eprintln!("{line}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn warns_only_for_unstable_knobs() {
        let lines = knob_warnings([
            "PATH",
            "ERALLM_API_KEY",
            "ERALLM_CUDA_LIB_DIR",
            "ERALLM_QUANT_SITE",
            "ERALLM_PYTHON",
            "ERALLM_TEST_ASSETS",
            "ERALLM_CUDA_MTP",
            "Q38_SPEC_PLD",
            "PGEMV_TILE",
            "METAL_OPEN_LOCK",
            "METAL_DEVICE_WRAPPER_TYPE",
        ]);
        assert_eq!(
            lines,
            vec![
                "warning: unstable dev knob ERALLM_CUDA_MTP is set",
                "warning: unstable dev knob METAL_OPEN_LOCK is set",
                "warning: unstable dev knob PGEMV_TILE is set",
                "warning: unstable dev knob Q38_SPEC_PLD is set",
            ]
        );
    }
}
