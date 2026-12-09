//! Optional local asset roots for asset-dependent tests and offline diagnostics.
//!
//! Every path resolves under `ERALLM_TEST_ASSETS` (default: repo-local `target/erallm-test-assets`),
//! so no host-specific path is compiled into the crate. CI never provides these assets; tests that
//! need them are `#[ignore]` and skip when the directory is absent.

use std::path::PathBuf;

/// Environment variable naming the local asset root.
pub const ENV_TEST_ASSETS: &str = "ERALLM_TEST_ASSETS";
/// Default asset root when [`ENV_TEST_ASSETS`] is unset.
pub const DEFAULT_TEST_ASSETS: &str = "target/erallm-test-assets";

/// Asset root directory.
pub fn root() -> PathBuf {
    std::env::var_os(ENV_TEST_ASSETS)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(DEFAULT_TEST_ASSETS))
}

/// `root()/rel` as an owned path string.
pub fn path(rel: &str) -> String {
    root().join(rel).to_string_lossy().into_owned()
}

/// Native v1 125B Sushi STQ 4bpw **Checkpoint**.
pub fn sushi_stq_4bpw() -> String {
    path("sushi_stq_4bpw")
}

/// Native v1 arm3b ragged asymmetric STQ **Checkpoint**.
pub fn arm3b_stq() -> String {
    path("arm3b_stq")
}

/// Native v1 Qwen4-35B-A3B wave2 tier-B **Checkpoint**.
pub fn qwen4_35b_tier_b() -> String {
    path("qwen4_35b_tier_b")
}

/// Offline layer-by-layer reference dumps for `q38c::run` checks.
pub fn layer_data() -> String {
    path("layer_data")
}
