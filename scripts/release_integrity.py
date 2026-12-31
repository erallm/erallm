#!/usr/bin/env python3
"""Single-source release integrity, ADR-0005/0007 device gate, and promotion engine (stdlib only).

Owning module for:
1. Remote GitHub Release asset SHA-256 authentication (API digest or byte-streaming fallback).
2. Strict ADR-0005 / ADR-0007 device gate receipt verification (RTX 4090 CUDA + Apple Silicon
   Metal archived JSON cross-checks + frozen tag `MSL_MANIFEST.sha256` verification).
3. Managed release-notes receipt section reconciliation pinned to an immutable receipt commit SHA.
4. Promotion-only verification of original uploaded release assets without rebuilding archives.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

MSL_MANIFEST_REL = "runtime/crates/erallm-metal/shaders/MSL_MANIFEST.sha256"
GATE_NOTES_START = "<!-- erallm-device-gates:start -->"
GATE_NOTES_END = "<!-- erallm-device-gates:end -->"
GATE_HEADING = "### Device gate receipts (ADR-0005 / ADR-0007)"

_SEMVER_PARTS_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")
_SHA256_LINE_RE = re.compile(r"^([0-9a-fA-F]{64})[ ][ \*](.+)$")
_SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
_SHA64_RE = re.compile(r"^[0-9a-f]{64}$")
_RTX4090_DEVICE_RE = re.compile(r"(?i)\b(?:nvidia\s+)?(?:geforce\s+)?rtx\s*4090\b")
_APPLE_SILICON_RE = re.compile(r"(?i)\bapple\s+m[1-9](?:\s+(?:pro|max|ultra))?\b")
_FAKE_DEVICE_RE = re.compile(r"(?i)\b(?:cpu|mock|none|dummy|fake|unknown)\b")

FetchBytesFn = Callable[[str, dict[str, str], float], tuple[int, bytes]]


def parse_ver_tuple(ver: str) -> tuple[int, int, int]:
    m = _SEMVER_PARTS_RE.fullmatch(ver.strip())
    if not m:
        raise ValueError(f"invalid version `{ver}` (expected X.Y.Z)")
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)))


def release_archive_names(ver: str) -> set[str]:
    """Canonical downloadable binary/runtime archive filenames for a release version."""
    tag = f"v{ver}"
    archives = {
        f"erallm-{tag}-aarch64-apple-darwin.tar.gz",
        f"erallm-{tag}-x86_64-unknown-linux-gnu-nocuda.tar.gz",
        f"erallm-{tag}-aarch64-unknown-linux-gnu-nocuda.tar.gz",
        f"erallm-{tag}-x86_64-pc-windows-msvc-nocuda.zip",
        f"erallm-{tag}-x86_64-pc-windows-msvc-cuda12.zip",
        f"erallm-{tag}-x86_64-pc-windows-msvc-cuda12-runtime.zip",
    }
    if parse_ver_tuple(ver) > (0, 3, 0):
        archives.add(f"erallm-{tag}-x86_64-unknown-linux-gnu-cuda12.tar.gz")
        archives.add(f"erallm-{tag}-x86_64-unknown-linux-gnu-cuda12-runtime.tar.gz")
    return archives


def release_asset_names(ver: str) -> set[str]:
    """All required GitHub Release assets for `ver` (archives, checksums, and SBOM)."""
    assets = release_archive_names(ver) | {"SHA256SUMS.txt"}
    if parse_ver_tuple(ver) > (0, 3, 0):
        assets.add(f"erallm-v{ver}-sbom.cdx.json")
    return assets


def parse_checksum_manifest(text: str) -> tuple[dict[str, str], list[str]]:
    sums: dict[str, str] = {}
    errors: list[str] = []
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        m = _SHA256_LINE_RE.match(line)
        if not m:
            errors.append(f"SHA256SUMS.txt:{lineno}: malformed line")
            continue
        name = m.group(2).strip()
        if name in sums:
            errors.append(f"SHA256SUMS.txt:{lineno}: duplicate entry `{name}`")
            continue
        sums[name] = m.group(1).lower()
    return sums, errors


_USER_AGENT = "erallm-release-integrity/1.0 (+https://github.com/erallm/erallm)"


def _gh_headers(url: str, accept: str, token: str = "") -> dict[str, str]:
    headers = {"User-Agent": _USER_AGENT, "Accept": accept}
    if token and "api.github.com" in url:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _default_fetch_bytes(url: str, headers: dict[str, str], timeout: float) -> tuple[int, bytes]:
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(getattr(resp, "status", 200)), resp.read()
    except urllib.error.HTTPError as exc:
        return int(exc.code), exc.read() if exc.fp else b""
    except Exception:
        return 0, b""


def _stream_url_sha256(url: str, headers: dict[str, str], timeout: float) -> tuple[int, str, int]:
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = int(getattr(resp, "status", 200))
            h = hashlib.sha256()
            total = 0
            while chunk := resp.read(65536):
                h.update(chunk)
                total += len(chunk)
            return status, h.hexdigest(), total
    except urllib.error.HTTPError as exc:
        return int(exc.code), "", 0
    except Exception:
        return 0, "", 0


def parse_api_sha256_digest(meta: dict[str, Any]) -> str | None:
    """Return validated lowercase 64-hex SHA-256 from GitHub asset `digest`, or None if absent."""
    api_digest = meta.get("digest")
    if not isinstance(api_digest, str) or not api_digest.startswith("sha256:"):
        return None
    hex_part = api_digest.removeprefix("sha256:").strip().lower()
    return hex_part if _SHA64_RE.fullmatch(hex_part) else None


def resolve_remote_asset_sha256(
    meta: dict[str, Any],
    *,
    asset_name: str = "",
    fallback_url: str = "",
    token: str = "",
    timeout: float = 60.0,
    fetch_bytes: FetchBytesFn | None = None,
) -> tuple[str, str]:
    """Authenticate a remote GitHub Release asset's SHA-256 (API digest or byte download).

    Fails closed (raises ValueError) if the asset is incomplete, lacks a downloadable URL when
    API digest is absent, fails HTTP download, or returns zero bytes.
    """
    name = asset_name or str(meta.get("name") or "<unknown>")
    state = meta.get("state")
    size = meta.get("size")
    if state != "uploaded" or not isinstance(size, int) or size <= 0:
        raise ValueError(f"remote asset `{name}` is incomplete (state={state!r}, size={size!r})")

    api_sha = parse_api_sha256_digest(meta)
    if api_sha is not None:
        return api_sha, "api-digest"

    dl_url = str(meta.get("url") or meta.get("browser_download_url") or fallback_url or "").strip()
    if not dl_url:
        raise ValueError(f"remote asset `{name}` lacks API digest and download URL")
    headers = _gh_headers(dl_url, "application/octet-stream", token)
    if fetch_bytes is not None:
        st, data = fetch_bytes(dl_url, headers, timeout)
        if st != 200 or not data:
            raise ValueError(f"failed to fetch remote asset `{name}` (HTTP {st})")
        return hashlib.sha256(data).hexdigest(), "downloaded-bytes"
    st, digest, nbytes = _stream_url_sha256(dl_url, headers, timeout)
    if st != 200 or nbytes <= 0:
        raise ValueError(f"failed to stream remote asset `{name}` (HTTP {st})")
    return digest, "downloaded-bytes"


def verify_release_sums_and_assets(
    release_payload: dict[str, Any],
    ver: str,
    *,
    allow_prerelease: bool = False,
    token: str = "",
    timeout: float = 60.0,
    expected_sums_sha256: str = "",
    fetch_bytes: FetchBytesFn | None = None,
) -> tuple[bool, str, dict[str, str]]:
    """Verify GitHub Release state, uploaded assets, authenticated SHA256SUMS.txt, and asset SHAs."""
    tag, expected_assets = f"v{ver}", release_asset_names(ver)
    assets_by_name = {
        a["name"]: a
        for a in release_payload.get("assets", [])
        if isinstance(a, dict) and isinstance(a.get("name"), str)
    }
    if release_payload.get("tag_name") != tag:
        return False, f"tag_name `{release_payload.get('tag_name')}` != `{tag}`", {}
    if release_payload.get("draft") is not False:
        return False, f"release draft={release_payload.get('draft')!r} (must be False)", {}
    if not allow_prerelease and release_payload.get("prerelease") is not False:
        return (
            False,
            f"release prerelease={release_payload.get('prerelease')!r} (must be False for promoted release)",
            {},
        )

    missing = sorted(expected_assets - set(assets_by_name))
    if missing:
        return False, f"missing asset(s): {', '.join(missing)}", {}

    bad_assets: list[str] = []
    for name in sorted(expected_assets):
        meta = assets_by_name[name]
        state = meta.get("state")
        size = meta.get("size")
        if state != "uploaded":
            bad_assets.append(f"{name}(state={state!r})")
        elif not isinstance(size, int) or size <= 0:
            bad_assets.append(f"{name}(size={size!r})")
    if bad_assets:
        return False, f"invalid/incomplete asset(s): {', '.join(bad_assets)}", {}

    sums_meta = assets_by_name["SHA256SUMS.txt"]
    sums_url = str(
        sums_meta.get("browser_download_url")
        or sums_meta.get("url")
        or f"https://github.com/erallm/erallm/releases/download/{tag}/SHA256SUMS.txt"
    )
    accept = "application/octet-stream" if "api.github.com" in sums_url else "text/plain, */*"
    s_st, s_bytes = (fetch_bytes or _default_fetch_bytes)(
        sums_url, _gh_headers(sums_url, accept, token), timeout
    )
    if s_st != 200 or not s_bytes:
        return False, f"SHA256SUMS.txt HTTP {s_st}", {}

    actual_sums_sha = hashlib.sha256(s_bytes).hexdigest()
    trusted_sums_sha = parse_api_sha256_digest(sums_meta)
    exp_clean = expected_sums_sha256.strip().lower()
    if exp_clean:
        if not _SHA64_RE.fullmatch(exp_clean):
            return False, f"invalid expected_sums_sha256 `{expected_sums_sha256}`", {}
        if actual_sums_sha != exp_clean:
            msg = f"SHA256SUMS.txt raw bytes ({actual_sums_sha[:12]}) != attested expected_sums_sha256 ({exp_clean[:12]})"
            return False, msg, {}
        if trusted_sums_sha is not None and trusted_sums_sha != exp_clean:
            msg = f"SHA256SUMS.txt GitHub API digest ({trusted_sums_sha[:12]}) != attested expected_sums_sha256 ({exp_clean[:12]})"
            return False, msg, {}
    elif trusted_sums_sha is None:
        return (
            False,
            "SHA256SUMS.txt lacks a trusted GitHub API digest (incomplete verification)",
            {},
        )
    if trusted_sums_sha is not None and actual_sums_sha != trusted_sums_sha:
        return False, "SHA256SUMS.txt raw bytes vs trusted digest mismatch", {}

    sums_map, sums_errs = parse_checksum_manifest(s_bytes.decode("utf-8", errors="replace"))
    if sums_errs:
        return False, "; ".join(sums_errs[:3]), {}

    required_hashed = expected_assets - {"SHA256SUMS.txt"}
    missing_hashes = sorted(required_hashed - set(sums_map))
    if missing_hashes:
        return False, f"SHA256SUMS.txt missing entries: {', '.join(missing_hashes)}", {}

    verified_shas: dict[str, str] = {"SHA256SUMS.txt": actual_sums_sha}
    digest_errors: list[str] = []
    for name in sorted(required_hashed):
        fallback = f"https://github.com/erallm/erallm/releases/download/{tag}/{name}"
        try:
            remote_sha, _src = resolve_remote_asset_sha256(
                assets_by_name[name],
                asset_name=name,
                fallback_url=fallback,
                token=token,
                timeout=timeout,
                fetch_bytes=fetch_bytes,
            )
        except ValueError as exc:
            digest_errors.append(str(exc))
            continue
        if remote_sha != sums_map[name]:
            digest_errors.append(
                f"{name} SHA-256 mismatch (remote={remote_sha[:12]}, sums={sums_map[name][:12]})"
            )
        else:
            verified_shas[name] = remote_sha

    if digest_errors:
        return False, "; ".join(digest_errors[:3]), {}
    return (
        True,
        f"{tag} published with {len(expected_assets)} verified uploaded assets",
        verified_shas,
    )


def _norm_ws(text: str) -> str:
    return " ".join(text.strip().lower().split())


def _git_head_sha(repo_root: Path) -> str:
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return ""
    sha = proc.stdout.strip()
    return sha if proc.returncode == 0 and _SHA40_RE.fullmatch(sha) else ""


_RECEIPT_REL_PATTERN = r"eval/published/[A-Za-z0-9._/-]+\.json"
_RECEIPT_REL_RE = re.compile(rf"^{_RECEIPT_REL_PATTERN}$")


def _check_local_path_exact(root: Path, rel: str) -> str | None:
    cur = root
    for part in Path(rel).parts:
        if not cur.is_dir() or part not in os.listdir(cur):
            return f"missing or case-mismatched path component `{part}` in `{rel}`"
        cur = cur / part
        if cur.is_symlink():
            return f"must not traverse or be a symlink: `{rel}`"
    return None


def _validate_receipt_rel_path(ref: Any, label: str) -> tuple[str, str | None]:
    if not isinstance(ref, str) or not ref.strip():
        return "", f"receipt missing `{label}.receipt_ref`"
    clean = ref.strip()
    p = Path(clean)
    if p.is_absolute() or "\\" in clean or ".." in p.parts:
        return (
            "",
            f"receipt `{label}.receipt_ref` must be relative under eval/published/: `{clean}`",
        )
    canon = p.as_posix()
    if p.parts[:2] != ("eval", "published") or not _RECEIPT_REL_RE.fullmatch(canon):
        return "", f"receipt `{label}.receipt_ref` must match `{_RECEIPT_REL_PATTERN}`: `{clean}`"
    return canon, None


def _load_archived_receipt(
    root: Path, ref: Any, label: str
) -> tuple[str, dict[str, Any] | None, str | None]:
    clean, err = _validate_receipt_rel_path(ref, label)
    if err:
        return "", None, err
    path_issue = _check_local_path_exact(root, clean)
    if path_issue:
        return "", None, f"receipt `{label}.receipt_ref` {path_issue}"
    resolved_root = root.resolve()
    target = (resolved_root / clean).resolve()
    try:
        target.relative_to(resolved_root / "eval" / "published")
    except ValueError:
        return "", None, f"receipt `{label}.receipt_ref` escapes `eval/published/`: `{clean}`"
    if not target.is_file() or target.stat().st_size <= 0:
        return "", None, f"receipt `{label}.receipt_ref` missing or empty file `{clean}`"
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return "", None, f"receipt `{label}.receipt_ref` invalid JSON `{clean}`: {exc}"
    if not isinstance(payload, dict):
        return "", None, f"receipt `{label}.receipt_ref` must be a JSON object: `{clean}`"
    return clean, payload, None


def _validate_device_gate_doc(
    doc: dict[str, Any],
    ver: str,
    *,
    expected_sha: str,
    expected_msl_sha: str,
    load_archived: Callable[[Any, str], tuple[str, dict[str, Any] | None, str | None]],
) -> tuple[list[str], str, dict[str, dict[str, str]]]:
    errs: list[str] = []
    if doc.get("version") != ver or doc.get("tag") != f"v{ver}":
        errs.append(f"receipt version/tag mismatch (expected {ver}/v{ver})")
    sha = doc.get("commit_sha")
    if not isinstance(sha, str) or not _SHA40_RE.fullmatch(sha):
        errs.append("receipt commit_sha must be a 40-char lowercase git SHA")
        sha = ""
    elif expected_sha and sha != expected_sha:
        errs.append(f"receipt commit_sha `{sha}` != expected `{expected_sha}`")

    manifest_rel = f"eval/published/release_gates/v{ver}.json"

    def _load_gate_archive(ref: Any, label: str) -> tuple[str, dict[str, Any] | None, str | None]:
        clean, path_err = _validate_receipt_rel_path(ref, label)
        if path_err:
            return "", None, path_err
        if clean == manifest_rel:
            return "", None, f"{label} receipt_ref must not point to manifest `{manifest_rel}`"
        return load_archived(clean, label)

    gates = doc.get("gates")
    if not isinstance(gates, dict):
        errs.append("receipt missing `gates` object")
        return errs, sha, {}

    def _check_archive(
        arch: dict[str, Any], ref: str, kind: str, dev_re: re.Pattern[str], sum_dev: str
    ) -> None:
        if arch.get("status") != "pass":
            errs.append(
                f"archived {kind} receipt `{ref}` status must be `pass`, got `{arch.get('status')!r}`"
            )
        if sha and arch.get("commit_sha") != sha:
            errs.append(
                f"archived {kind} receipt `{ref}` commit_sha `{arch.get('commit_sha')!r}` != `{sha}`"
            )
        adev = arch.get("device")
        if not isinstance(adev, str) or not dev_re.search(adev) or _FAKE_DEVICE_RE.search(adev):
            errs.append(f"archived {kind} receipt `{ref}` invalid device `{adev!r}`")
        elif sum_dev and _norm_ws(adev) != _norm_ws(sum_dev):
            errs.append(f"archived {kind} receipt `{ref}` device `{adev}` != summary `{sum_dev}`")

    def _check_summary_dev(val: Any, pat: re.Pattern[str], field: str, desc: str) -> str:
        if not isinstance(val, str) or not pat.search(val) or _FAKE_DEVICE_RE.search(val):
            errs.append(f"receipt `{field}` must identify {desc} (ADR-0005), got `{val!r}`")
            return ""
        return val.strip()

    cuda = gates.get("cuda")
    cuda_info: dict[str, str] = {}
    if not isinstance(cuda, dict):
        errs.append("receipt missing `gates.cuda` object")
    else:
        if cuda.get("status") != "pass":
            errs.append("receipt `gates.cuda.status` must be `pass`")
        if c_dev := _check_summary_dev(
            cuda.get("device"), _RTX4090_DEVICE_RE, "gates.cuda.device", "an NVIDIA RTX 4090"
        ):
            cuda_info["device"] = c_dev
        c_ref, c_arch, c_ref_err = _load_gate_archive(cuda.get("receipt_ref"), "gates.cuda")
        if c_ref_err:
            errs.append(c_ref_err)
        elif c_arch is not None:
            cuda_info["receipt_ref"] = c_ref
            _check_archive(c_arch, c_ref, "CUDA", _RTX4090_DEVICE_RE, cuda_info.get("device", ""))

    metal = gates.get("metal")
    metal_info: dict[str, str] = {}
    if not isinstance(metal, dict):
        errs.append("receipt missing `gates.metal` object")
    else:
        if metal.get("status") != "pass":
            errs.append("receipt `gates.metal.status` must be `pass`")
        if m_dev := _check_summary_dev(
            metal.get("device"), _APPLE_SILICON_RE, "gates.metal.device", "Apple Silicon"
        ):
            metal_info["device"] = m_dev
        if metal.get("shader_manifest_zero_ulp") is not True:
            errs.append("receipt `gates.metal.shader_manifest_zero_ulp` must be true")
        m_sha = metal.get("shader_manifest_sha256")
        if not isinstance(m_sha, str) or not _SHA64_RE.fullmatch(m_sha):
            errs.append(
                "receipt `gates.metal.shader_manifest_sha256` must be a 64-char lowercase SHA-256"
            )
        elif expected_msl_sha and m_sha != expected_msl_sha:
            errs.append(
                f"receipt `gates.metal.shader_manifest_sha256` `{m_sha}` != frozen tag `{expected_msl_sha}`"
            )
        else:
            metal_info["shader_manifest_sha256"] = m_sha
        m_ref, m_arch, m_ref_err = _load_gate_archive(metal.get("receipt_ref"), "gates.metal")
        if m_ref_err:
            errs.append(m_ref_err)
        elif m_arch is not None:
            metal_info["receipt_ref"] = m_ref
            _check_archive(m_arch, m_ref, "Metal", _APPLE_SILICON_RE, metal_info.get("device", ""))
            if m_arch.get("shader_manifest_zero_ulp") is not True:
                errs.append(
                    f"archived Metal receipt `{m_ref}` shader_manifest_zero_ulp must be true"
                )
            arch_msl = m_arch.get("shader_manifest_sha256")
            if not isinstance(arch_msl, str) or (expected_msl_sha and arch_msl != expected_msl_sha):
                errs.append(
                    f"archived Metal receipt `{m_ref}` shader_manifest_sha256 `{arch_msl!r}` != frozen tag `{expected_msl_sha}`"
                )
    c_seen, m_seen = cuda_info.get("receipt_ref", ""), metal_info.get("receipt_ref", "")
    if c_seen and m_seen and c_seen == m_seen:
        errs.append(f"CUDA and Metal receipts must reference distinct archive files (`{c_seen}`)")
    return errs, sha, {"cuda": cuda_info, "metal": metal_info}


def inspect_device_gate_receipts(
    root: Path,
    ver: str,
    *,
    expected_sha: str = "",
    tag_root: Path | None = None,
    receipt_sha: str = "",
) -> dict[str, Any]:
    """Verify ADR-0005 / ADR-0007 RTX 4090 (CUDA) and Apple Silicon (Metal) device gate receipts."""
    receipt_rel = f"eval/published/release_gates/v{ver}.json"
    receipt_path = root / receipt_rel
    resolved_receipt_sha = receipt_sha.strip() or _git_head_sha(root)
    result: dict[str, Any] = {
        "version": ver,
        "tag": f"v{ver}",
        "receipt_manifest": receipt_rel,
        "receipt_commit_sha": resolved_receipt_sha,
        "ready": False,
        "errors": [],
        "gates": {},
    }
    _, doc, load_err = _load_archived_receipt(root, receipt_rel, "manifest")
    if load_err or doc is None:
        result["errors"].append(load_err or f"missing device gate receipt `{receipt_rel}`")
        return result

    shader_base = (tag_root if tag_root is not None else root).resolve()
    msl_path = shader_base / MSL_MANIFEST_REL
    pre_errs: list[str] = []
    expected_msl_sha = ""
    if not msl_path.is_file() or msl_path.stat().st_size <= 0:
        pre_errs.append(
            f"missing frozen tag shader manifest `{MSL_MANIFEST_REL}` under `{shader_base}`"
        )
    else:
        expected_msl_sha = hashlib.sha256(msl_path.read_bytes()).hexdigest()
        result["expected_shader_manifest_sha256"] = expected_msl_sha

    val_errs, sha, gates_out = _validate_device_gate_doc(
        doc,
        ver,
        expected_sha=expected_sha,
        expected_msl_sha=expected_msl_sha,
        load_archived=lambda ref, lbl: _load_archived_receipt(root, ref, lbl),
    )
    errs = pre_errs + val_errs
    c_rel = gates_out.get("cuda", {}).get("receipt_ref", "")
    m_rel = gates_out.get("metal", {}).get("receipt_ref", "")
    if not errs and c_rel and m_rel:
        c_p, m_p = root / c_rel, root / m_rel
        if c_p.samefile(m_p) or c_p.samefile(receipt_path) or m_p.samefile(receipt_path):
            errs.append("manifest, CUDA archive, and Metal archive must be distinct physical files")
    result["errors"] = errs
    result["ready"] = len(errs) == 0
    if result["ready"]:
        result["commit_sha"] = sha
        result["gates"] = gates_out
    return result


def _fetch_json_obj(
    get_fn: Callable[[str, str], tuple[int, bytes]], url: str, accept: str, label: str
) -> tuple[dict[str, Any] | None, str | None]:
    st, raw = get_fn(url, accept)
    if st != 200 or not raw:
        return None, f"failed to fetch `{label}` (HTTP {st})"
    try:
        obj = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return None, f"invalid JSON in `{label}`: {exc}"
    return (obj, None) if isinstance(obj, dict) else (None, f"`{label}` must be a JSON object")


def verify_live_release_device_receipts(
    release_payload: dict[str, Any],
    ver: str,
    *,
    repo: str = "erallm/erallm",
    allow_prerelease: bool = False,
    token: str = "",
    timeout: float = 15.0,
    fetch_bytes: FetchBytesFn | None = None,
) -> tuple[bool, str]:
    """Verify stable GitHub Release notes link pinned ADR-0005/0007 receipts bound to tag SHA + MSL."""
    tag = f"v{ver}"
    if release_payload.get("prerelease") is True:
        if allow_prerelease:
            return True, f"{tag} prerelease (device gate receipts pending promotion)"
        return False, f"{tag} prerelease=True (not promoted)"

    body = str(release_payload.get("body") or "")
    span = _find_gate_section_span(body)
    gate_text = body[span[0] : span[1]] if span is not None else body
    if re.search(r"\bPENDING\b", gate_text):
        return False, f"{tag} stable release notes still mark device gates PENDING"
    if parse_ver_tuple(ver) <= (0, 3, 0):
        return True, f"{tag} pre-v0.4.0 release notes verified (no PENDING marker)"

    manifest_rel = f"eval/published/release_gates/{tag}.json"
    link_re = re.compile(
        rf"https://github\.com/{re.escape(repo)}/blob/([0-9a-f]{{40}})/([^\s)\]>\"'`]+)"
    )
    linked: dict[str, set[str]] = {}
    for m in link_re.finditer(body):
        if _RECEIPT_REL_RE.fullmatch(m.group(2)):
            linked.setdefault(m.group(2), set()).add(m.group(1))
    if manifest_rel not in linked:
        return False, f"{tag} stable release notes missing pinned link to `{manifest_rel}`"
    if len(linked[manifest_rel]) != 1:
        n = len(linked[manifest_rel])
        return False, f"{tag} release manifest `{manifest_rel}` must pin 1 SHA (found {n})"
    receipt_sha = next(iter(linked[manifest_rel]))

    fetcher = fetch_bytes or _default_fetch_bytes
    _get = lambda url, accept: fetcher(url, _gh_headers(url, accept, token), timeout)  # noqa: E731
    api_base, raw_base = (
        f"https://api.github.com/repos/{repo}",
        f"https://raw.githubusercontent.com/{repo}",
    )
    gh_acc, raw_acc = "application/vnd.github+json", "application/json, text/plain, */*"

    ref_doc, err = _fetch_json_obj(_get, f"{api_base}/git/ref/tags/{tag}", gh_acc, f"tag ref {tag}")
    if err or ref_doc is None:
        return False, err or f"missing tag ref `{tag}`"
    ref_obj: dict[str, Any] = r if isinstance(r := ref_doc.get("object"), dict) else {}
    tag_sha = str(ref_obj.get("sha") or "")
    if ref_obj.get("type") == "tag" and _SHA40_RE.fullmatch(tag_sha):
        tag_doc, err_t = _fetch_json_obj(
            _get, f"{api_base}/git/tags/{tag_sha}", gh_acc, f"annotated tag {tag}"
        )
        if err_t or tag_doc is None:
            return False, err_t or f"missing annotated tag `{tag}`"
        inner: dict[str, Any] = r if isinstance(r := tag_doc.get("object"), dict) else {}
        tag_sha = str(inner.get("sha") or "")
    if not _SHA40_RE.fullmatch(tag_sha):
        return False, f"tag `{tag}` did not resolve to a 40-char commit SHA (`{tag_sha!r}`)"

    st_m, raw_msl = _get(f"{raw_base}/{tag_sha}/{MSL_MANIFEST_REL}", "text/plain, */*")
    if st_m != 200 or not raw_msl:
        return False, f"failed to fetch `{MSL_MANIFEST_REL}` at `{tag_sha[:12]}` (HTTP {st_m})"
    expected_msl_sha = hashlib.sha256(raw_msl).hexdigest()

    manifest_doc, err_m = _fetch_json_obj(
        _get,
        f"{raw_base}/{receipt_sha}/{manifest_rel}",
        raw_acc,
        f"{manifest_rel}@{receipt_sha[:12]}",
    )
    if err_m or manifest_doc is None:
        return False, err_m or f"invalid `{manifest_rel}`"

    def _remote_archived(ref: Any, label: str) -> tuple[str, dict[str, Any] | None, str | None]:
        clean, path_err = _validate_receipt_rel_path(ref, label)
        if path_err:
            return "", None, path_err
        pins = linked.get(clean)
        if not pins:
            return (
                "",
                None,
                f"release notes missing pinned link to `{clean}` at `{receipt_sha[:12]}`",
            )
        if pins != {receipt_sha}:
            return "", None, f"release receipt `{clean}` must pin only `{receipt_sha[:12]}`"
        payload, fetch_err = _fetch_json_obj(
            _get, f"{raw_base}/{receipt_sha}/{clean}", raw_acc, f"{clean}@{receipt_sha[:12]}"
        )
        return (clean, payload, None) if not fetch_err else ("", None, fetch_err)

    errs, _sha, gates_out = _validate_device_gate_doc(
        manifest_doc,
        ver,
        expected_sha=tag_sha,
        expected_msl_sha=expected_msl_sha,
        load_archived=_remote_archived,
    )
    if errs:
        return False, "; ".join(errs[:3])
    return (
        True,
        f"{tag} verified pinned receipts at {receipt_sha[:12]} "
        f"(CUDA: {gates_out['cuda']['device']}; Metal: {gates_out['metal']['device']})",
    )


def render_device_gate_block(
    gate_doc: dict[str, Any], *, repo: str, commit_sha: str, receipt_sha: str = ""
) -> str:
    """Render the managed ADR-0005 / ADR-0007 release notes section pinned to receipt_sha."""
    ref_pin = receipt_sha.strip() or str(gate_doc.get("receipt_commit_sha") or "").strip() or "main"
    if gate_doc.get("ready"):
        c = gate_doc["gates"]["cuda"]
        m = gate_doc["gates"]["metal"]
        c_url = f"https://github.com/{repo}/blob/{ref_pin}/{c['receipt_ref']}"
        m_url = f"https://github.com/{repo}/blob/{ref_pin}/{m['receipt_ref']}"
        manifest_url = f"https://github.com/{repo}/blob/{ref_pin}/{gate_doc['receipt_manifest']}"
        body = (
            f"VERIFIED for `{commit_sha}` "
            f"(manifest [`{gate_doc['receipt_manifest']}`]({manifest_url}) at `{ref_pin[:12]}`): "
            f"CUDA ({c['device']}): [`{c['receipt_ref']}`]({c_url}); "
            f"Metal ({m['device']}, 0-ULP shader manifest `{m['shader_manifest_sha256'][:12]}`): "
            f"[`{m['receipt_ref']}`]({m_url})."
        )
    else:
        reasons = "; ".join(gate_doc.get("errors", [])[:3]) or "receipt manifest missing"
        ver = gate_doc.get("version", "unknown")
        body = (
            f"PENDING: Published as a GitHub pre-release because verified RTX 4090 (CUDA) + "
            f"Apple Silicon (Metal) device gate receipts (`eval/published/release_gates/v{ver}.json` "
            f"on `main`) are not yet verified for `{commit_sha}` ({reasons}; ADR-0005 / ADR-0007)."
        )
    return f"{GATE_NOTES_START}\n{GATE_HEADING}\n\n{body}\n{GATE_NOTES_END}"


def _find_gate_section_span(body: str) -> tuple[int, int] | None:
    s_idx = body.find(GATE_NOTES_START)
    if s_idx != -1:
        e_idx = body.find(GATE_NOTES_END, s_idx)
        if e_idx != -1:
            return s_idx, e_idx + len(GATE_NOTES_END)
    m = re.search(rf"^{re.escape(GATE_HEADING)}\s*$", body, flags=re.MULTILINE)
    if m is not None:
        nxt = re.search(r"^#{2,3}\s+", body[m.end() :], flags=re.MULTILINE)
        return m.start(), (m.end() + nxt.start() if nxt else len(body))
    return None


def reconcile_release_notes(
    existing_body: str,
    gate_doc: dict[str, Any],
    *,
    repo: str,
    commit_sha: str,
    receipt_sha: str = "",
) -> tuple[str, bool]:
    """Update only the managed device-gate section while preserving unrelated release notes."""
    managed = render_device_gate_block(
        gate_doc, repo=repo, commit_sha=commit_sha, receipt_sha=receipt_sha
    )
    body = existing_body or ""
    span = _find_gate_section_span(body)
    if span is not None:
        prefix = body[: span[0]].rstrip("\n")
        suffix = body[span[1] :].lstrip("\n")
        parts = [p for p in (prefix, managed, suffix) if p]
        updated = "\n\n".join(parts) + "\n"
    elif body.strip() in ("", "PENDING"):
        updated = managed + "\n"
    else:
        updated = body.rstrip() + "\n\n" + managed + "\n"
    return updated, updated != body


def verify_existing_release_for_promotion(
    release_payload: dict[str, Any],
    ver: str,
    gate_doc: dict[str, Any],
    *,
    repo: str,
    commit_sha: str,
    receipt_sha: str = "",
    token: str = "",
    timeout: float = 60.0,
    expected_sums_sha256: str = "",
    fetch_bytes: FetchBytesFn | None = None,
) -> dict[str, Any]:
    """Verify an existing GitHub Release for promotion/notes refresh without rebuilding archives."""
    if not gate_doc.get("ready"):
        errs = "; ".join(gate_doc.get("errors", [])[:3]) or "device gate receipts not verified"
        raise ValueError(f"refusing promotion without verified ADR-0005/0007 receipts: {errs}")

    ok, detail, verified_shas = verify_release_sums_and_assets(
        release_payload,
        ver,
        allow_prerelease=True,
        token=token,
        timeout=timeout,
        expected_sums_sha256=expected_sums_sha256,
        fetch_bytes=fetch_bytes,
    )
    if not ok:
        raise ValueError(f"existing release asset verification failed: {detail}")

    existing_prerelease = bool(release_payload.get("prerelease"))
    existing_body = str(release_payload.get("body") or "")
    updated_body, should_update_notes = reconcile_release_notes(
        existing_body,
        gate_doc,
        repo=repo,
        commit_sha=commit_sha,
        receipt_sha=receipt_sha,
    )
    return {
        "mode": "promote",
        "version": ver,
        "existing_prerelease": existing_prerelease,
        "should_promote": existing_prerelease,
        "should_update_notes": should_update_notes,
        "verified_assets": sorted(verified_shas),
        "updated_body": updated_body,
    }
