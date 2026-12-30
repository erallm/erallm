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
        raise ValueError(
            f"remote asset `{name}` lacks API digest and download URL; refusing unverified pass"
        )
    headers = {
        "User-Agent": "erallm-release-integrity/1.0 (+https://github.com/erallm/erallm)",
        "Accept": "application/octet-stream",
    }
    if token and "api.github.com" in dl_url:
        headers["Authorization"] = f"Bearer {token}"

    if fetch_bytes is not None:
        st, data = fetch_bytes(dl_url, headers, timeout)
        if st != 200 or not data:
            raise ValueError(
                f"failed to fetch remote asset `{name}` for SHA-256 verification (HTTP {st})"
            )
        return hashlib.sha256(data).hexdigest(), "downloaded-bytes"

    st, digest, nbytes = _stream_url_sha256(dl_url, headers, timeout)
    if st != 200 or nbytes <= 0:
        raise ValueError(
            f"failed to stream remote asset `{name}` for SHA-256 verification (HTTP {st})"
        )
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
    tag = f"v{ver}"
    expected_assets = release_asset_names(ver)
    got_tag = release_payload.get("tag_name")
    is_draft = release_payload.get("draft")
    is_pre = release_payload.get("prerelease")
    raw_assets = release_payload.get("assets", [])
    assets_by_name = {
        a["name"]: a for a in raw_assets if isinstance(a, dict) and isinstance(a.get("name"), str)
    }

    if got_tag != tag:
        return False, f"tag_name `{got_tag}` != `{tag}`", {}
    if is_draft is not False:
        return False, f"release draft={is_draft!r} (must be False)", {}
    if not allow_prerelease and is_pre is not False:
        return False, f"release prerelease={is_pre!r} (must be False for promoted release)", {}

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
    headers = {
        "User-Agent": "erallm-release-integrity/1.0 (+https://github.com/erallm/erallm)",
        "Accept": "application/octet-stream" if "api.github.com" in sums_url else "text/plain, */*",
    }
    if token and "api.github.com" in sums_url:
        headers["Authorization"] = f"Bearer {token}"
    fetcher = fetch_bytes or _default_fetch_bytes
    s_st, s_bytes = fetcher(sums_url, headers, timeout)
    if s_st != 200 or not s_bytes:
        return False, f"SHA256SUMS.txt HTTP {s_st}", {}

    actual_sums_sha = hashlib.sha256(s_bytes).hexdigest()
    trusted_sums_sha = parse_api_sha256_digest(sums_meta)
    if trusted_sums_sha is None:
        exp_clean = expected_sums_sha256.strip().lower()
        if exp_clean and _SHA64_RE.fullmatch(exp_clean):
            trusted_sums_sha = exp_clean
        else:
            return (
                False,
                "SHA256SUMS.txt lacks a trusted GitHub API digest (incomplete verification)",
                {},
            )
    if actual_sums_sha != trusted_sums_sha:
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


def _load_archived_receipt(
    root: Path, ref: Any, label: str
) -> tuple[str, dict[str, Any] | None, str | None]:
    if not isinstance(ref, str) or not ref.strip():
        return "", None, f"receipt missing `{label}.receipt_ref`"
    clean = ref.strip()
    p = Path(clean)
    if p.is_absolute() or "\\" in clean or ".." in p.parts:
        return (
            "",
            None,
            f"receipt `{label}.receipt_ref` must be a relative path under eval/published/: `{clean}`",
        )
    if not p.parts or p.parts[:2] != ("eval", "published"):
        return (
            "",
            None,
            f"receipt `{label}.receipt_ref` must live under `eval/published/`: `{clean}`",
        )
    resolved_root = root.resolve()
    target = (resolved_root / p).resolve()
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
    if not receipt_path.is_file():
        result["errors"].append(f"missing device gate receipt `{receipt_rel}`")
        return result
    try:
        doc = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        result["errors"].append(f"invalid device gate receipt JSON: {exc}")
        return result
    if not isinstance(doc, dict):
        result["errors"].append("device gate receipt must be a JSON object")
        return result

    errs: list[str] = []
    if doc.get("version") != ver or doc.get("tag") != f"v{ver}":
        errs.append(f"receipt version/tag mismatch (expected {ver}/v{ver})")
    sha = doc.get("commit_sha")
    if not isinstance(sha, str) or not _SHA40_RE.fullmatch(sha):
        errs.append("receipt commit_sha must be a 40-char lowercase git SHA")
        sha = ""
    elif expected_sha and sha != expected_sha:
        errs.append(f"receipt commit_sha `{sha}` != expected `{expected_sha}`")

    shader_base = (tag_root if tag_root is not None else root).resolve()
    msl_path = shader_base / MSL_MANIFEST_REL
    expected_msl_sha = ""
    if not msl_path.is_file() or msl_path.stat().st_size <= 0:
        errs.append(
            f"missing frozen tag shader manifest `{MSL_MANIFEST_REL}` under `{shader_base}`"
        )
    else:
        expected_msl_sha = hashlib.sha256(msl_path.read_bytes()).hexdigest()
        result["expected_shader_manifest_sha256"] = expected_msl_sha

    gates = doc.get("gates")
    if not isinstance(gates, dict):
        errs.append("receipt missing `gates` object")
        result["errors"] = errs
        return result

    # CUDA gate: ADR-0005 requires RTX 4090 receipt with passing archived JSON bound to commit_sha.
    cuda = gates.get("cuda")
    cuda_info: dict[str, str] = {}
    if not isinstance(cuda, dict):
        errs.append("receipt missing `gates.cuda` object")
    else:
        if cuda.get("status") != "pass":
            errs.append("receipt `gates.cuda.status` must be `pass`")
        c_dev = cuda.get("device")
        if (
            not isinstance(c_dev, str)
            or not _RTX4090_DEVICE_RE.search(c_dev)
            or _FAKE_DEVICE_RE.search(c_dev)
        ):
            errs.append(
                f"receipt `gates.cuda.device` must identify an NVIDIA RTX 4090 (ADR-0005), got `{c_dev!r}`"
            )
        else:
            cuda_info["device"] = c_dev.strip()
        c_ref, c_arch, c_ref_err = _load_archived_receipt(
            root, cuda.get("receipt_ref"), "gates.cuda"
        )
        if c_ref_err:
            errs.append(c_ref_err)
        elif c_arch is not None:
            cuda_info["receipt_ref"] = c_ref
            if c_arch.get("status") != "pass":
                errs.append(
                    f"archived CUDA receipt `{c_ref}` status must be `pass`, got `{c_arch.get('status')!r}`"
                )
            if sha and c_arch.get("commit_sha") != sha:
                errs.append(
                    f"archived CUDA receipt `{c_ref}` commit_sha `{c_arch.get('commit_sha')!r}` != `{sha}`"
                )
            arch_dev = c_arch.get("device")
            if (
                not isinstance(arch_dev, str)
                or not _RTX4090_DEVICE_RE.search(arch_dev)
                or _FAKE_DEVICE_RE.search(arch_dev)
            ):
                errs.append(
                    f"archived CUDA receipt `{c_ref}` device must be RTX 4090, got `{arch_dev!r}`"
                )
            elif "device" in cuda_info and _norm_ws(arch_dev) != _norm_ws(cuda_info["device"]):
                errs.append(
                    f"archived CUDA receipt `{c_ref}` device `{arch_dev}` != summary `{cuda_info['device']}`"
                )

    # Metal gate: ADR-0005/0007 requires Apple Silicon + 0-ULP + frozen tag MSL_MANIFEST.sha256.
    metal = gates.get("metal")
    metal_info: dict[str, str] = {}
    if not isinstance(metal, dict):
        errs.append("receipt missing `gates.metal` object")
    else:
        if metal.get("status") != "pass":
            errs.append("receipt `gates.metal.status` must be `pass`")
        m_dev = metal.get("device")
        if (
            not isinstance(m_dev, str)
            or not _APPLE_SILICON_RE.search(m_dev)
            or _FAKE_DEVICE_RE.search(m_dev)
        ):
            errs.append(
                f"receipt `gates.metal.device` must identify Apple Silicon (ADR-0005), got `{m_dev!r}`"
            )
        else:
            metal_info["device"] = m_dev.strip()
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
        m_ref, m_arch, m_ref_err = _load_archived_receipt(
            root, metal.get("receipt_ref"), "gates.metal"
        )
        if m_ref_err:
            errs.append(m_ref_err)
        elif m_arch is not None:
            metal_info["receipt_ref"] = m_ref
            if m_arch.get("status") != "pass":
                errs.append(
                    f"archived Metal receipt `{m_ref}` status must be `pass`, got `{m_arch.get('status')!r}`"
                )
            if sha and m_arch.get("commit_sha") != sha:
                errs.append(
                    f"archived Metal receipt `{m_ref}` commit_sha `{m_arch.get('commit_sha')!r}` != `{sha}`"
                )
            arch_dev = m_arch.get("device")
            if (
                not isinstance(arch_dev, str)
                or not _APPLE_SILICON_RE.search(arch_dev)
                or _FAKE_DEVICE_RE.search(arch_dev)
            ):
                errs.append(
                    f"archived Metal receipt `{m_ref}` device must be Apple Silicon, got `{arch_dev!r}`"
                )
            elif "device" in metal_info and _norm_ws(arch_dev) != _norm_ws(metal_info["device"]):
                errs.append(
                    f"archived Metal receipt `{m_ref}` device `{arch_dev}` != summary `{metal_info['device']}`"
                )
            if m_arch.get("shader_manifest_zero_ulp") is not True:
                errs.append(
                    f"archived Metal receipt `{m_ref}` shader_manifest_zero_ulp must be true"
                )
            arch_msl = m_arch.get("shader_manifest_sha256")
            if not isinstance(arch_msl, str) or (expected_msl_sha and arch_msl != expected_msl_sha):
                errs.append(
                    f"archived Metal receipt `{m_ref}` shader_manifest_sha256 `{arch_msl!r}` != frozen tag `{expected_msl_sha}`"
                )

    result["errors"] = errs
    result["ready"] = len(errs) == 0
    if result["ready"]:
        result["commit_sha"] = sha
        result["gates"] = {"cuda": cuda_info, "metal": metal_info}
    return result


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
    if GATE_NOTES_START in body and GATE_NOTES_END in body:
        s_idx = body.index(GATE_NOTES_START)
        e_idx = body.index(GATE_NOTES_END, s_idx) + len(GATE_NOTES_END)
        updated = body[:s_idx] + managed + body[e_idx:]
    elif (m := re.search(rf"^{re.escape(GATE_HEADING)}\s*$", body, flags=re.MULTILINE)) is not None:
        nxt = re.search(r"^#{2,3}\s+", body[m.end() :], flags=re.MULTILINE)
        end_idx = m.end() + nxt.start() if nxt else len(body)
        prefix = body[: m.start()].rstrip("\n")
        suffix = body[end_idx:].lstrip("\n")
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
