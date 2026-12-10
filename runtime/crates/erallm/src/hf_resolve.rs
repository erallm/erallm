//! Hugging Face Hub model reference resolution (local cache lookup + `hf` CLI delegation).
//!
//! Zero Rust TLS or HTTP client dependencies: resolves `<org>/<repo>[:rev]` first from the
//! standard Hugging Face Hub cache (`HF_HUB_CACHE` / `HUGGINGFACE_HUB_CACHE` / `HF_HOME` /
//! `XDG_CACHE_HOME` / `HOME`) and, when online, delegates downloads to `hf` or `huggingface-cli`
//! on `PATH`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::SystemTime;

use anyhow::{bail, Context, Result};

/// A `<MODEL>` value that names a Hugging Face repository (`org/repo[:rev]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HfRef<'a> {
    /// Repository owner/organization segment.
    pub org: &'a str,
    /// Repository name segment.
    pub name: &'a str,
    /// Full `org/repo` identifier.
    pub repo: &'a str,
    /// Optional git revision (`branch`, `tag`, or commit SHA).
    pub rev: Option<&'a str>,
}

fn hf_segment_ok(s: &str) -> bool {
    !s.is_empty()
        && !s.starts_with('.')
        && s.chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
}

fn hf_rev_ok(rev: &str) -> bool {
    if rev.is_empty() || rev.starts_with('/') || rev.ends_with('/') {
        return false;
    }
    if !rev
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '/'))
    {
        return false;
    }
    rev.split('/')
        .all(|seg| !seg.is_empty() && seg != "." && seg != "..")
}

fn is_safe_snapshot_name(name: &str) -> bool {
    !name.is_empty() && name != "." && name != ".." && !name.contains('/') && !name.contains('\\')
}

/// Parse `<org>/<repo>[:rev]` into an [`HfRef`], rejecting paths and traversal sequences.
pub fn parse_hf_ref(raw: &str) -> Option<HfRef<'_>> {
    let (repo, rev) = match raw.split_once(':') {
        Some((r, v)) => (r, Some(v)),
        None => (raw, None),
    };
    let (org, name) = repo.split_once('/')?;
    if !hf_segment_ok(org) || !hf_segment_ok(name) {
        return None;
    }
    if let Some(v) = rev {
        if !hf_rev_ok(v) {
            return None;
        }
    }
    Some(HfRef {
        org,
        name,
        repo,
        rev,
    })
}

/// Cache directory name inside the Hugging Face Hub cache (`models--<org>--<repo>`).
pub fn repo_cache_dir_name(hf: &HfRef<'_>) -> String {
    format!("models--{}--{}", hf.org, hf.name)
}

fn non_empty_env(env_var: &impl Fn(&str) -> Option<String>, key: &str) -> Option<String> {
    env_var(key).and_then(|v| {
        let trimmed = v.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        }
    })
}

/// Locate the Hugging Face Hub cache root following standard environment precedence.
pub fn hf_hub_cache_dir(env_var: impl Fn(&str) -> Option<String>) -> Option<PathBuf> {
    if let Some(v) = non_empty_env(&env_var, "HF_HUB_CACHE") {
        return Some(PathBuf::from(v));
    }
    if let Some(v) = non_empty_env(&env_var, "HUGGINGFACE_HUB_CACHE") {
        return Some(PathBuf::from(v));
    }
    if let Some(v) = non_empty_env(&env_var, "HF_HOME") {
        return Some(PathBuf::from(v).join("hub"));
    }
    if let Some(v) = non_empty_env(&env_var, "XDG_CACHE_HOME") {
        return Some(PathBuf::from(v).join("huggingface").join("hub"));
    }
    let home = non_empty_env(&env_var, "HOME").or_else(|| non_empty_env(&env_var, "USERPROFILE"));
    home.map(|h| {
        PathBuf::from(h)
            .join(".cache")
            .join("huggingface")
            .join("hub")
    })
}

/// Whether `HF_HUB_OFFLINE` requests offline-only model resolution.
pub fn is_offline_env(env_var: impl Fn(&str) -> Option<String>) -> bool {
    non_empty_env(&env_var, "HF_HUB_OFFLINE")
        .is_some_and(|v| matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
}

fn is_valid_snapshot(dir: &Path) -> bool {
    dir.is_dir() && dir.join("manifest.json").is_file()
}

fn snapshot_mtime(dir: &Path) -> SystemTime {
    fs::metadata(dir.join("manifest.json"))
        .and_then(|m| m.modified())
        .or_else(|_| fs::metadata(dir).and_then(|m| m.modified()))
        .unwrap_or(SystemTime::UNIX_EPOCH)
}

/// Scan `cache_root` for a cached `erallm-checkpoint` snapshot matching `hf`.
pub fn find_cached_snapshot(cache_root: &Path, hf: &HfRef<'_>) -> Option<PathBuf> {
    let repo_dir = cache_root.join(repo_cache_dir_name(hf));
    let snapshots_dir = repo_dir.join("snapshots");
    let ref_name = hf.rev.unwrap_or("main");

    let ref_path = repo_dir.join("refs").join(ref_name);
    if let Ok(commit_raw) = fs::read_to_string(&ref_path) {
        let commit = commit_raw.trim();
        if is_safe_snapshot_name(commit) {
            let cand = snapshots_dir.join(commit);
            if is_valid_snapshot(&cand) {
                return Some(cand);
            }
        }
    }

    if let Some(rev) = hf.rev {
        if is_safe_snapshot_name(rev) {
            let cand = snapshots_dir.join(rev);
            if is_valid_snapshot(&cand) {
                return Some(cand);
            }
        }
        return None;
    }

    let entries = fs::read_dir(&snapshots_dir).ok()?;
    let mut candidates: Vec<(SystemTime, String, PathBuf)> = entries
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| is_valid_snapshot(p))
        .map(|p| {
            let name = p
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            (snapshot_mtime(&p), name, p)
        })
        .collect();
    candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
    candidates.into_iter().next().map(|(_, _, p)| p)
}

#[cfg(unix)]
fn is_executable_file(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    fs::metadata(path).is_ok_and(|m| m.is_file() && (m.permissions().mode() & 0o111 != 0))
}

#[cfg(not(unix))]
fn is_executable_file(path: &Path) -> bool {
    path.is_file()
}

/// Locate `hf` (preferred) or `huggingface-cli` on `PATH`.
pub fn find_hf_cli(env_var: impl Fn(&str) -> Option<String>) -> Option<PathBuf> {
    let path_env = non_empty_env(&env_var, "PATH")?;
    let dirs: Vec<PathBuf> = std::env::split_paths(&path_env).collect();
    #[cfg(windows)]
    let names = [
        "hf.exe",
        "hf.cmd",
        "hf",
        "huggingface-cli.exe",
        "huggingface-cli.cmd",
        "huggingface-cli",
    ];
    #[cfg(not(windows))]
    let names = ["hf", "huggingface-cli"];

    for name in names {
        for dir in &dirs {
            let cand = dir.join(name);
            if is_executable_file(&cand) {
                return Some(cand);
            }
        }
    }
    None
}

fn format_download_hint(hf: &HfRef<'_>) -> String {
    let rev = hf.rev.map_or(String::new(), |r| format!(" --revision {r}"));
    format!("hf download {}{rev} --local-dir {}", hf.repo, hf.name)
}

/// Download `hf` via `bin` (`hf` or `huggingface-cli`), inheriting stderr progress and capturing
/// the returned snapshot path from stdout.
pub fn download_via_hf_cli(bin: &Path, hf: &HfRef<'_>) -> Result<PathBuf> {
    let mut cmd = Command::new(bin);
    cmd.arg("download").arg(hf.repo);
    if let Some(rev) = hf.rev {
        cmd.arg("--revision").arg(rev);
    }
    let output = cmd
        .stdin(Stdio::null())
        .stderr(Stdio::inherit())
        .stdout(Stdio::piped())
        .output()
        .with_context(|| format!("spawn {} download {}", bin.display(), hf.repo))?;

    if !output.status.success() {
        let hint = format_download_hint(hf);
        bail!(
            "`{} download {}` failed with status {}. Try running manually:\n  {hint}",
            bin.display(),
            hf.repo,
            output.status
        );
    }

    let stdout = String::from_utf8(output.stdout)
        .with_context(|| format!("{} download emitted non-UTF-8 stdout", bin.display()))?;
    let snapshot_line = stdout
        .lines()
        .rev()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .with_context(|| {
            format!(
                "{} download produced no snapshot path on stdout",
                bin.display()
            )
        })?;
    let snapshot_dir = PathBuf::from(snapshot_line);
    if !is_valid_snapshot(&snapshot_dir) {
        bail!(
            "downloaded snapshot '{}' is missing manifest.json (only native erallm-checkpoint v1 Checkpoints are supported)",
            snapshot_dir.display()
        );
    }
    Ok(snapshot_dir)
}

/// Core testable `<MODEL>` resolver supporting local paths, HF cache lookup, `--offline`, and
/// `hf` CLI download delegation.
pub fn resolve_model_ref_with<E, Env, Dl>(
    raw: &str,
    exists: E,
    offline: bool,
    env_var: Env,
    downloader: Dl,
) -> Result<PathBuf>
where
    E: Fn(&Path) -> bool,
    Env: Fn(&str) -> Option<String>,
    Dl: Fn(&Path, &HfRef<'_>) -> Result<PathBuf>,
{
    let path = PathBuf::from(raw);
    if exists(&path) {
        return Ok(path);
    }
    let Some(hf) = parse_hf_ref(raw) else {
        return Ok(path);
    };

    let cache_root = hf_hub_cache_dir(&env_var);
    if let Some(root) = &cache_root {
        if let Some(snapshot) = find_cached_snapshot(root, &hf) {
            return Ok(snapshot);
        }
    }

    let expected_cache = cache_root
        .as_ref()
        .map(|root| {
            root.join(repo_cache_dir_name(&hf))
                .join("snapshots")
                .display()
                .to_string()
        })
        .unwrap_or_else(|| {
            format!(
                "~/.cache/huggingface/hub/{}/snapshots",
                repo_cache_dir_name(&hf)
            )
        });
    let hint = format_download_hint(&hf);

    if offline || is_offline_env(&env_var) {
        bail!(
            "offline mode: '{raw}' is not a local directory and was not found in the Hugging Face cache ({expected_cache}).\nDownload it when online:\n  {hint}\nthen run with the local directory: erallm <COMMAND> {}",
            hf.name
        );
    }

    if let Some(bin) = find_hf_cli(&env_var) {
        return downloader(&bin, &hf);
    }

    bail!(
        "'{raw}' is not a local directory and was not found in the Hugging Face cache ({expected_cache}); neither `hf` nor `huggingface-cli` was found on PATH.\nDownload it first:\n  {hint}\nthen run with the local directory: erallm <COMMAND> {}",
        hf.name
    );
}

/// Resolve `<MODEL>` using the live process filesystem, environment, and `hf` CLI if present.
pub fn resolve_model_ref(raw: &str, offline: bool) -> Result<PathBuf> {
    resolve_model_ref_with(
        raw,
        Path::exists,
        offline,
        |key| std::env::var(key).ok(),
        download_via_hf_cli,
    )
}

/// Pure offline/no-cache resolution check used by CLI documentation contract tests.
#[cfg(test)]
pub fn resolve_model_ref_offline_only(
    raw: &str,
    exists: impl Fn(&Path) -> bool,
) -> Result<PathBuf> {
    resolve_model_ref_with(
        raw,
        exists,
        true,
        |_| None,
        |_, _| bail!("unexpected downloader invocation in offline contract check"),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use erallm_runtime::fixtures;
    use std::collections::HashMap;

    fn env_from<'a>(pairs: &'a [(&'a str, String)]) -> impl Fn(&str) -> Option<String> + 'a {
        let map: HashMap<&str, String> = pairs.iter().cloned().collect();
        move |k| map.get(k).cloned()
    }

    fn write_snapshot(cache_root: &Path, org: &str, name: &str, commit: &str) -> PathBuf {
        let snap = cache_root
            .join(format!("models--{org}--{name}"))
            .join("snapshots")
            .join(commit);
        fs::create_dir_all(&snap).unwrap();
        fs::write(snap.join("manifest.json"), b"{}").unwrap();
        snap
    }

    #[test]
    fn parse_hf_ref_validates_segments_and_revisions() {
        let r = parse_hf_ref("erallm-dev/Qwen4-35B-A3B-EraLLM-4.2bpw").unwrap();
        assert_eq!(r.org, "erallm-dev");
        assert_eq!(r.name, "Qwen4-35B-A3B-EraLLM-4.2bpw");
        assert_eq!(r.rev, None);

        let r = parse_hf_ref("erallm-dev/model:refs/tags/v1.0").unwrap();
        assert_eq!(r.rev, Some("refs/tags/v1.0"));

        for bad in [
            "/abs/dir",
            "./rel/dir",
            "../up/dir",
            "a/b/c",
            "plain",
            "org/repo:../escape",
            "org/repo:/leading",
            "org/repo:trailing/",
            "org/repo:",
        ] {
            assert!(parse_hf_ref(bad).is_none(), "expected None for {bad}");
        }
    }

    #[test]
    fn cache_lookup_hits_via_hf_hub_cache_and_hf_home() {
        let root = fixtures::scratch_dir("hf_resolve_cache_hit");
        let hub_cache = root.join("custom_hub");
        let snap_main = write_snapshot(&hub_cache, "erallm-dev", "demo", "commit_aaa");
        let refs_dir = hub_cache.join("models--erallm-dev--demo").join("refs");
        fs::create_dir_all(&refs_dir).unwrap();
        fs::write(refs_dir.join("main"), "commit_aaa\n").unwrap();

        let env = [("HF_HUB_CACHE", hub_cache.to_string_lossy().into_owned())];
        let resolved = resolve_model_ref_with(
            "erallm-dev/demo",
            |_| false,
            true,
            env_from(&env),
            |_, _| panic!("must not invoke downloader on cache hit"),
        )
        .unwrap();
        assert_eq!(resolved, snap_main);

        // HF_HOME -> $HF_HOME/hub precedence
        let hf_home = root.join("hf_home");
        let snap_home = write_snapshot(&hf_home.join("hub"), "erallm-dev", "home-model", "c123");
        let env_home = [("HF_HOME", hf_home.to_string_lossy().into_owned())];
        let resolved_home = resolve_model_ref_with(
            "erallm-dev/home-model",
            |_| false,
            true,
            env_from(&env_home),
            |_, _| panic!("must not invoke downloader on HF_HOME cache hit"),
        )
        .unwrap();
        assert_eq!(resolved_home, snap_home);

        fixtures::cleanup(&root);
    }

    #[test]
    fn cache_lookup_resolves_explicit_refs_and_rejects_missing_rev() {
        let root = fixtures::scratch_dir("hf_resolve_refs");
        let hub = root.join("hub");
        let snap_main = write_snapshot(&hub, "erallm-dev", "m", "sha_main");
        let snap_v1 = write_snapshot(&hub, "erallm-dev", "m", "sha_v1");
        let refs_dir = hub.join("models--erallm-dev--m").join("refs");
        fs::create_dir_all(&refs_dir).unwrap();
        fs::write(refs_dir.join("main"), "sha_main\n").unwrap();
        fs::write(refs_dir.join("v1.0"), "sha_v1\n").unwrap();

        let env = [("HF_HUB_CACHE", hub.to_string_lossy().into_owned())];
        let got_v1 = resolve_model_ref_with(
            "erallm-dev/m:v1.0",
            |_| false,
            true,
            env_from(&env),
            |_, _| panic!("should hit cache"),
        )
        .unwrap();
        assert_eq!(got_v1, snap_v1);

        // Direct commit SHA matches snapshots/<sha>
        let got_sha = resolve_model_ref_with(
            "erallm-dev/m:sha_main",
            |_| false,
            true,
            env_from(&env),
            |_, _| panic!("should hit cache"),
        )
        .unwrap();
        assert_eq!(got_sha, snap_main);

        // Unknown explicit revision must NOT fall back to main snapshot
        let err = resolve_model_ref_with(
            "erallm-dev/m:v9.9",
            |_| false,
            true,
            env_from(&env),
            |_, _| panic!("offline must not download"),
        )
        .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("offline mode"), "{msg}");
        assert!(
            msg.contains("hf download erallm-dev/m --revision v9.9 --local-dir m"),
            "{msg}"
        );
        assert!(msg.contains("models--erallm-dev--m"), "{msg}");

        fixtures::cleanup(&root);
    }

    #[test]
    fn cache_lookup_falls_back_to_latest_snapshot_and_xdg_home_precedence() {
        let root = fixtures::scratch_dir("hf_resolve_fallback_xdg");
        let xdg = root.join("xdg");
        let xdg_hub = xdg.join("huggingface").join("hub");
        let snap = write_snapshot(&xdg_hub, "erallm-dev", "no-refs", "snap_only");
        // No refs/main file: unpinned org/repo falls back to valid snapshot with manifest.json.
        let env_xdg = [
            ("XDG_CACHE_HOME", xdg.to_string_lossy().into_owned()),
            (
                "HOME",
                root.join("unused_home").to_string_lossy().into_owned(),
            ),
        ];
        let got = resolve_model_ref_with(
            "erallm-dev/no-refs",
            |_| false,
            true,
            env_from(&env_xdg),
            |_, _| panic!("should hit XDG cache"),
        )
        .unwrap();
        assert_eq!(got, snap);

        // HOME/.cache/huggingface/hub fallback when higher vars unset.
        let home = root.join("user_home");
        let home_hub = home.join(".cache").join("huggingface").join("hub");
        let snap_home = write_snapshot(&home_hub, "erallm-dev", "from-home", "c999");
        let env_home = [("HOME", home.to_string_lossy().into_owned())];
        let got_home = resolve_model_ref_with(
            "erallm-dev/from-home",
            |_| false,
            true,
            env_from(&env_home),
            |_, _| panic!("should hit HOME cache"),
        )
        .unwrap();
        assert_eq!(got_home, snap_home);

        fixtures::cleanup(&root);
    }

    #[test]
    fn offline_env_blocks_download_and_missing_cli_gives_actionable_hint() {
        let root = fixtures::scratch_dir("hf_resolve_offline");
        let hub = root.join("empty_hub");
        let env_offline = [
            ("HF_HUB_CACHE", hub.to_string_lossy().into_owned()),
            ("HF_HUB_OFFLINE", "1".to_string()),
        ];
        let err = resolve_model_ref_with(
            "erallm-dev/Qwen4-35B-A3B-EraLLM-4.2bpw",
            |_| false,
            false,
            env_from(&env_offline),
            |_, _| panic!("HF_HUB_OFFLINE=1 must not invoke downloader"),
        )
        .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("offline mode"), "{msg}");
        assert!(
            msg.contains("models--erallm-dev--Qwen4-35B-A3B-EraLLM-4.2bpw"),
            "{msg}"
        );
        assert!(
            msg.contains(
                "hf download erallm-dev/Qwen4-35B-A3B-EraLLM-4.2bpw --local-dir Qwen4-35B-A3B-EraLLM-4.2bpw"
            ),
            "{msg}"
        );

        let env_no_cli = [
            ("HF_HUB_CACHE", hub.to_string_lossy().into_owned()),
            ("PATH", root.join("no_bin").to_string_lossy().into_owned()),
        ];
        let err = resolve_model_ref_with(
            "erallm-dev/Qwen4-35B-A3B-EraLLM-4.2bpw:v1.0",
            |_| false,
            false,
            env_from(&env_no_cli),
            |_, _| panic!("no hf cli on PATH"),
        )
        .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("neither `hf` nor `huggingface-cli`"), "{msg}");
        assert!(
            msg.contains(
                "hf download erallm-dev/Qwen4-35B-A3B-EraLLM-4.2bpw --revision v1.0 --local-dir Qwen4-35B-A3B-EraLLM-4.2bpw"
            ),
            "{msg}"
        );

        fixtures::cleanup(&root);
    }

    #[cfg(unix)]
    #[test]
    fn hf_cli_delegation_verifies_manifest_and_returns_snapshot() {
        use std::os::unix::fs::PermissionsExt;

        let root = fixtures::scratch_dir("hf_resolve_cli_stub");
        let bin_dir = root.join("bin");
        let snap_dir = root.join("downloaded_snap");
        fs::create_dir_all(&bin_dir).unwrap();
        fs::create_dir_all(&snap_dir).unwrap();
        fs::write(snap_dir.join("manifest.json"), b"{}").unwrap();

        let stub = bin_dir.join("hf");
        let script = format!("#!/bin/sh\necho \"{}\"\n", snap_dir.display());
        fs::write(&stub, script).unwrap();
        fs::set_permissions(&stub, fs::Permissions::from_mode(0o755)).unwrap();

        let env = [
            (
                "HF_HUB_CACHE",
                root.join("empty_hub").to_string_lossy().into_owned(),
            ),
            ("PATH", bin_dir.to_string_lossy().into_owned()),
        ];
        let resolved = resolve_model_ref_with(
            "erallm-dev/demo:v2",
            |_| false,
            false,
            env_from(&env),
            download_via_hf_cli,
        )
        .unwrap();
        assert_eq!(resolved, snap_dir);

        // Missing manifest.json in downloaded dir must fail closed.
        fs::remove_file(snap_dir.join("manifest.json")).unwrap();
        let err = resolve_model_ref_with(
            "erallm-dev/demo:v2",
            |_| false,
            false,
            env_from(&env),
            download_via_hf_cli,
        )
        .unwrap_err();
        assert!(err.to_string().contains("missing manifest.json"), "{err}");

        fixtures::cleanup(&root);
    }
}
