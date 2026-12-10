//! Security and operational option helpers for `erallm serve` (API keys, loopback checks, Host allowlist).

use std::net::IpAddr;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};

/// Read non-empty, non-`#` comment API keys from `path`, rejecting files with zero keys.
pub fn load_api_key_file(path: &Path) -> Result<Vec<String>> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("read --api-key-file {}", path.display()))?;
    let keys: Vec<String> = raw
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .map(String::from)
        .collect();
    if keys.is_empty() {
        bail!("--api-key-file '{}' contains no API keys", path.display());
    }
    Ok(keys)
}

fn push_unique(out: &mut Vec<String>, item: String) {
    if !out.contains(&item) {
        out.push(item);
    }
}

/// Resolve configured API keys from CLI `--api-key`, `--api-key-file`, or env fallback `ERALLM_API_KEY`.
pub fn resolve_api_keys_with(
    cli_keys: &[String],
    key_files: &[PathBuf],
    env_var: impl Fn(&str) -> Option<String>,
) -> Result<Vec<String>> {
    let mut keys = Vec::new();
    for key in cli_keys {
        push_unique(&mut keys, key.clone());
    }
    for path in key_files {
        for key in load_api_key_file(path)? {
            push_unique(&mut keys, key);
        }
    }
    if cli_keys.is_empty() && key_files.is_empty() {
        if let Some(env_key) = env_var("ERALLM_API_KEY") {
            let trimmed = env_key.trim();
            if !trimmed.is_empty() {
                push_unique(&mut keys, trimmed.to_string());
            }
        }
    }
    Ok(keys)
}

/// Strip surrounding whitespace and optional IPv6 brackets (`"[::1]"` -> `"::1"`) for binding.
pub fn normalize_bind_host(host: &str) -> &str {
    let trimmed = host.trim();
    trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(trimmed)
}

/// Whether `host` targets loopback (`127.0.0.1`, `::1`, `localhost`, or any loopback IP).
pub fn is_loopback_host(host: &str) -> bool {
    let unbracketed = normalize_bind_host(host);
    if unbracketed.eq_ignore_ascii_case("localhost") {
        return true;
    }
    unbracketed
        .parse::<IpAddr>()
        .is_ok_and(|ip| ip.is_loopback())
}

/// Security warning emitted when serving on a non-loopback address without an API key.
pub fn non_loopback_no_key_warning(host: &str, api_keys: &[String]) -> Option<String> {
    if !is_loopback_host(host) && api_keys.is_empty() {
        Some(format!(
            "warning: binding erallm serve to non-loopback host '{host}' without an API key exposes the server unauthenticated; set --api-key, --api-key-file, or ERALLM_API_KEY"
        ))
    } else {
        None
    }
}

/// Default `Host` header allowlist protecting loopback binds from DNS rebinding.
pub fn default_allowed_hosts(host: &str) -> Vec<String> {
    if is_loopback_host(host) {
        let mut allowed = vec!["127.0.0.1".into(), "localhost".into(), "::1".into()];
        let unbracketed = normalize_bind_host(host).to_ascii_lowercase();
        if !unbracketed.is_empty() && !allowed.iter().any(|h| h == &unbracketed) {
            allowed.push(unbracketed);
        }
        allowed
    } else {
        Vec::new()
    }
}

/// Resolve the effective `Host` header allowlist from the bind address plus explicit
/// `--allowed-host` entries (`"*"` disables `Host` filtering).
pub fn resolve_allowed_hosts(bind_host: &str, extra_hosts: &[String]) -> Vec<String> {
    if extra_hosts.iter().any(|h| h.trim() == "*") {
        return Vec::new();
    }
    let mut allowed = default_allowed_hosts(bind_host);
    for raw in extra_hosts {
        let trimmed = raw.trim();
        let unbracketed = trimmed
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
            .unwrap_or(trimmed)
            .to_ascii_lowercase();
        if !unbracketed.is_empty() && !allowed.iter().any(|h| h == &unbracketed) {
            allowed.push(unbracketed);
        }
    }
    allowed
}
