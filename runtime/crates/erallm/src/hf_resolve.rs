//! Hugging Face Hub model reference resolution (local cache lookup + `hf` CLI delegation).
//!
//! Zero Rust TLS or HTTP client dependencies: resolves `<org>/<repo>[:rev]` first from the
//! standard Hugging Face Hub cache (`HF_HUB_CACHE` / `HUGGINGFACE_HUB_CACHE` / `HF_HOME` /
//! `XDG_CACHE_HOME` / `HOME`) and, when online, delegates downloads to `hf` or `huggingface-cli`
//! on `PATH`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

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
        && !s.starts_with('-')
        && s.chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
}

fn hf_rev_ok(rev: &str) -> bool {
    if rev.is_empty() || rev.starts_with('-') || rev.starts_with('/') || rev.ends_with('/') {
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

fn same_regular_file(src: &Path, dst: &Path) -> bool {
    let Ok(dst_lmeta) = fs::symlink_metadata(dst) else {
        return false;
    };
    if !dst_lmeta.file_type().is_file() {
        return false;
    }
    let Ok(src_meta) = fs::metadata(src) else {
        return false;
    };
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if src_meta.dev() == dst_lmeta.dev() && src_meta.ino() == dst_lmeta.ino() {
            return true;
        }
    }
    src_meta.len() == dst_lmeta.len() && src_meta.modified().ok() == dst_lmeta.modified().ok()
}

fn materialize_regular_file(src: &Path, dst: &Path) -> Result<()> {
    if same_regular_file(src, dst) {
        return Ok(());
    }
    let parent = dst.parent().context("materialized file missing parent")?;
    let name = dst
        .file_name()
        .and_then(|n| n.to_str())
        .context("materialized file missing UTF-8 name")?;
    let tmp = parent.join(format!(".erallm_mat_{}_{name}", std::process::id()));
    let _ = fs::remove_file(&tmp);
    if fs::hard_link(src, &tmp).is_err() {
        fs::copy(src, &tmp)
            .with_context(|| format!("materialize '{}' to '{}'", src.display(), dst.display()))?;
    }
    if let Err(err) = fs::rename(&tmp, dst) {
        let _ = fs::remove_file(&tmp);
        return Err(err).with_context(|| format!("replace materialized file '{}'", dst.display()));
    }
    Ok(())
}

const MAX_SNAPSHOT_DEPTH: usize = 16;

fn snapshot_tree_has_symlink(dir: &Path, depth: usize) -> Result<bool> {
    if depth > MAX_SNAPSHOT_DEPTH {
        bail!(
            "snapshot directory '{}' exceeds maximum nesting depth {MAX_SNAPSHOT_DEPTH}",
            dir.display()
        );
    }
    let entries = fs::read_dir(dir)
        .with_context(|| format!("read snapshot directory '{}'", dir.display()))?;
    for entry in entries {
        let entry =
            entry.with_context(|| format!("iterate snapshot directory '{}'", dir.display()))?;
        let path = entry.path();
        let ft = fs::symlink_metadata(&path)
            .with_context(|| format!("inspect '{}'", path.display()))?
            .file_type();
        if ft.is_symlink() {
            return Ok(true);
        }
        if ft.is_dir() && snapshot_tree_has_symlink(&path, depth + 1)? {
            return Ok(true);
        }
    }
    Ok(false)
}

fn materialize_snapshot_tree(
    src_dir: &Path,
    dst_dir: &Path,
    canon_blobs: &Path,
    depth: usize,
) -> Result<()> {
    if depth > MAX_SNAPSHOT_DEPTH {
        bail!(
            "snapshot directory '{}' exceeds maximum nesting depth {MAX_SNAPSHOT_DEPTH}",
            src_dir.display()
        );
    }
    let entries = fs::read_dir(src_dir)
        .with_context(|| format!("read snapshot directory '{}'", src_dir.display()))?;
    for entry in entries {
        let entry =
            entry.with_context(|| format!("iterate snapshot directory '{}'", src_dir.display()))?;
        let entry_path = entry.path();
        let ft = fs::symlink_metadata(&entry_path)
            .with_context(|| format!("inspect '{}'", entry_path.display()))?
            .file_type();
        let dst_path = dst_dir.join(entry.file_name());
        if ft.is_symlink() {
            let resolved = fs::canonicalize(&entry_path)
                .with_context(|| format!("resolve snapshot symlink '{}'", entry_path.display()))?;
            if !resolved.starts_with(canon_blobs) {
                bail!(
                    "refusing snapshot symlink '{}' pointing outside repository blobs/ ('{}')",
                    entry_path.display(),
                    resolved.display()
                );
            }
            if !fs::metadata(&resolved)?.is_file() {
                bail!(
                    "snapshot symlink '{}' does not point to a regular file",
                    entry_path.display()
                );
            }
            materialize_regular_file(&resolved, &dst_path)?;
        } else if ft.is_file() {
            materialize_regular_file(&entry_path, &dst_path)?;
        } else if ft.is_dir() {
            if let Ok(m) = fs::symlink_metadata(&dst_path) {
                if m.file_type().is_symlink() || !m.is_dir() {
                    bail!(
                        "refusing to use non-directory materialized path '{}'",
                        dst_path.display()
                    );
                }
            }
            fs::create_dir_all(&dst_path)
                .with_context(|| format!("create '{}'", dst_path.display()))?;
            materialize_snapshot_tree(&entry_path, &dst_path, canon_blobs, depth + 1)?;
        }
    }
    Ok(())
}

/// Ensure a resolved Hugging Face snapshot directory contains regular (non-symlink) files so
/// fail-closed `erallm_format::open_checkpoint` can load it without weakening symlink checks.
///
/// Standard Hugging Face Hub caches store snapshot entries as symlinks into sibling `blobs/`.
/// When symlinks are present, every symlink target is verified to stay inside the repository's
/// canonical `blobs/` directory and materialized via zero-copy hardlink (with copy fallback) into
/// `<repo_cache>/erallm-materialized/<commit>`.
pub fn materialize_hf_snapshot(snapshot_dir: &Path) -> Result<PathBuf> {
    let manifest_lmeta = fs::symlink_metadata(snapshot_dir.join("manifest.json"))
        .with_context(|| format!("inspect '{}'", snapshot_dir.join("manifest.json").display()))?;
    let needs_materialization =
        !manifest_lmeta.file_type().is_file() || snapshot_tree_has_symlink(snapshot_dir, 0)?;
    if !needs_materialization {
        return Ok(snapshot_dir.to_path_buf());
    }

    let commit_name = snapshot_dir
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|n| is_safe_snapshot_name(n))
        .with_context(|| {
            format!(
                "refusing to materialize symlinked snapshot with unsafe name '{}'",
                snapshot_dir.display()
            )
        })?;
    let snapshots_parent = snapshot_dir.parent().filter(|p| {
        p.file_name().and_then(|n| n.to_str()) == Some("snapshots")
    }).with_context(|| {
        format!(
            "refusing to materialize symlinked checkpoint outside a Hugging Face snapshots/ directory: '{}'",
            snapshot_dir.display()
        )
    })?;
    let repo_dir = snapshots_parent
        .parent()
        .context("missing HF repo cache root")?;
    let blobs_dir = repo_dir.join("blobs");
    let canon_blobs = fs::canonicalize(&blobs_dir).with_context(|| {
        format!(
            "missing Hugging Face blobs directory '{}' for symlinked snapshot '{}'",
            blobs_dir.display(),
            snapshot_dir.display()
        )
    })?;
    if !canon_blobs.is_dir() {
        bail!(
            "Hugging Face blobs path '{}' is not a directory",
            canon_blobs.display()
        );
    }

    let mat_root = repo_dir.join("erallm-materialized");
    if let Ok(m) = fs::symlink_metadata(&mat_root) {
        if m.file_type().is_symlink() || !m.is_dir() {
            bail!(
                "refusing to use non-directory materialized root '{}'",
                mat_root.display()
            );
        }
    }
    fs::create_dir_all(&mat_root).with_context(|| format!("create '{}'", mat_root.display()))?;
    let mat_dir = mat_root.join(commit_name);
    if let Ok(m) = fs::symlink_metadata(&mat_dir) {
        if m.file_type().is_symlink() || !m.is_dir() {
            bail!(
                "refusing to use non-directory materialized snapshot '{}'",
                mat_dir.display()
            );
        }
    }
    fs::create_dir_all(&mat_dir).with_context(|| format!("create '{}'", mat_dir.display()))?;

    materialize_snapshot_tree(snapshot_dir, &mat_dir, &canon_blobs, 0)?;

    if !fs::symlink_metadata(mat_dir.join("manifest.json")).is_ok_and(|m| m.file_type().is_file()) {
        bail!(
            "materialized snapshot '{}' is missing regular manifest.json",
            mat_dir.display()
        );
    }
    Ok(mat_dir)
}

/// Scan `cache_root` for a cached `erallm-checkpoint` snapshot matching `hf`.
///
/// Unpinned `org/repo` requires an explicit `refs/main` pointer (never guesses across
/// unrelated cached experimental revisions).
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
    }

    None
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
        "hf.bat",
        "huggingface-cli.exe",
        "huggingface-cli.cmd",
        "huggingface-cli.bat",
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
    if hf.repo.starts_with('-') || hf.rev.is_some_and(|r| r.starts_with('-')) {
        bail!("invalid Hugging Face reference '{}'", hf.repo);
    }
    let mut cmd = Command::new(bin);
    cmd.arg("download").arg(hf.repo);
    if let Some(rev) = hf.rev {
        cmd.arg(format!("--revision={rev}"));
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
            return materialize_hf_snapshot(&snapshot);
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
        let downloaded = downloader(&bin, &hf)?;
        return materialize_hf_snapshot(&downloaded);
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
#[path = "hf_resolve_tests.rs"]
mod tests;
