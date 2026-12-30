"""Single-source managed public version surfaces & live release verification (Python 3.11+ stdlib).

Shared by `scripts/release.py` across `check`, `prepare`, `prepare --dry-run`, `check-pr`,
and `verify-live`. Every managed surface derives its exact version and support-line bounds
from `Cargo.toml` `[workspace.package].version`.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from _release_parsers import replace_once

MANAGED_SURFACE_FILES: tuple[str, ...] = (
    "README.md",
    "website/src/data/metrics.ts",
    "website/public/llms.txt",
    "docs/quickstart.md",
    "RELEASES.md",
)
UNVERSIONED_STATIC_FILES: tuple[str, ...] = (
    "CONTRIBUTING.md",
    "ROADMAP.md",
    "docs/quickstart.md",
)
LIVE_CRATES: tuple[str, ...] = (
    "erallm-format",
    "erallm-assets",
    "erallm-runtime",
    "erallm-tokenizer",
    "erallm-cuda",
    "erallm-metal",
    "erallm-server",
    "erallm",
)
LIVE_PYPI_PACKAGES: tuple[str, ...] = (
    "erallm-format",
    "erallm-quant",
    "erallm-eval",
    "erallm",
)
_PLANNED_VER_RE = re.compile(r"^###\s+Planned\s+`v(\d+\.\d+\.\d+)`", re.MULTILINE)
_TAG_URL_RE = re.compile(r"/releases/tag/v\d+\.\d+\.\d+")
_SEMVER_PARTS_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")
_SHA256_LINE_RE = re.compile(r"^([0-9a-fA-F]{64})[ ][ \*](.+)$")
_SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
_SHA64_RE = re.compile(r"^[0-9a-f]{64}$")
_CUDA_DEVICE_RE = re.compile(
    r"(?i)\b(?:nvidia|geforce|rtx|gtx|tesla|quadro|titan|a100|h100|h200|b100|b200|l40s?|l4|t4|v100)\b"
)
_METAL_DEVICE_RE = re.compile(r"(?i)\b(?:apple\s+m[1-9]|m[1-9](?:\s+(?:pro|max|ultra))?)\b")
_FAKE_DEVICE_RE = re.compile(r"(?i)\b(?:cpu|mock|none|dummy|fake|unknown)\b")


def _parse_ver_tuple(ver: str) -> tuple[int, int, int]:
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
    if _parse_ver_tuple(ver) > (0, 3, 0):
        archives.add(f"erallm-{tag}-x86_64-unknown-linux-gnu-cuda12.tar.gz")
        archives.add(f"erallm-{tag}-x86_64-unknown-linux-gnu-cuda12-runtime.tar.gz")
    return archives


def release_asset_names(ver: str) -> set[str]:
    """All required GitHub Release assets for `ver` (archives, checksums, and SBOM)."""
    assets = release_archive_names(ver) | {"SHA256SUMS.txt"}
    if _parse_ver_tuple(ver) > (0, 3, 0):
        assets.add(f"erallm-v{ver}-sbom.cdx.json")
    return assets


def _parse_checksum_manifest(text: str) -> tuple[dict[str, str], list[str]]:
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


def _validate_receipt_ref(root: Path, ref: Any, label: str) -> tuple[str, str | None]:
    if not isinstance(ref, str) or not ref.strip():
        return "", f"receipt missing `{label}.receipt_ref`"
    clean = ref.strip()
    p = Path(clean)
    if p.is_absolute() or "\\" in clean or ".." in p.parts:
        return (
            "",
            f"receipt `{label}.receipt_ref` must be a relative path under eval/published/: `{clean}`",
        )
    if not p.parts or p.parts[:2] != ("eval", "published"):
        return "", f"receipt `{label}.receipt_ref` must live under `eval/published/`: `{clean}`"
    resolved_root = root.resolve()
    target = (resolved_root / p).resolve()
    try:
        target.relative_to(resolved_root / "eval" / "published")
    except ValueError:
        return "", f"receipt `{label}.receipt_ref` escapes `eval/published/`: `{clean}`"
    if not target.is_file() or target.stat().st_size <= 0:
        return "", f"receipt `{label}.receipt_ref` missing or empty file `{clean}`"
    return clean, None


def inspect_device_gate_receipts(root: Path, ver: str, *, expected_sha: str = "") -> dict[str, Any]:
    """Verify ADR-0005 / ADR-0007 RTX 4090 (CUDA) and Apple Silicon (Metal) device gate receipts."""
    receipt_rel = f"eval/published/release_gates/v{ver}.json"
    receipt_path = root / receipt_rel
    result: dict[str, Any] = {
        "version": ver,
        "tag": f"v{ver}",
        "receipt_manifest": receipt_rel,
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
    elif expected_sha and sha != expected_sha:
        errs.append(f"receipt commit_sha `{sha}` != expected `{expected_sha}`")
    gates = doc.get("gates")
    if not isinstance(gates, dict):
        errs.append("receipt missing `gates` object")
        result["errors"] = errs
        return result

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
            or not _CUDA_DEVICE_RE.search(c_dev)
            or _FAKE_DEVICE_RE.search(c_dev)
        ):
            errs.append(
                f"receipt `gates.cuda.device` must identify an NVIDIA CUDA GPU, got `{c_dev!r}`"
            )
        else:
            cuda_info["device"] = c_dev.strip()
        c_ref, c_ref_err = _validate_receipt_ref(root, cuda.get("receipt_ref"), "gates.cuda")
        if c_ref_err:
            errs.append(c_ref_err)
        else:
            cuda_info["receipt_ref"] = c_ref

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
            or not _METAL_DEVICE_RE.search(m_dev)
            or _FAKE_DEVICE_RE.search(m_dev)
        ):
            errs.append(
                f"receipt `gates.metal.device` must identify Apple Silicon, got `{m_dev!r}`"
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
        else:
            metal_info["shader_manifest_sha256"] = m_sha
        m_ref, m_ref_err = _validate_receipt_ref(root, metal.get("receipt_ref"), "gates.metal")
        if m_ref_err:
            errs.append(m_ref_err)
        else:
            metal_info["receipt_ref"] = m_ref

    result["errors"] = errs
    result["ready"] = len(errs) == 0
    if result["ready"]:
        result["commit_sha"] = sha
        result["gates"] = {"cuda": cuda_info, "metal": metal_info}
    return result


def verify_device_gate_receipts(
    root: Path, ver: str, *, expected_sha: str = ""
) -> tuple[bool, list[str]]:
    """Verify ADR-0005 / ADR-0007 RTX 4090 (CUDA) and Apple Silicon (Metal) device gate receipts."""
    info = inspect_device_gate_receipts(root, ver, expected_sha=expected_sha)
    return bool(info["ready"]), list(info["errors"])


class VersionLike(Protocol):
    @property
    def major(self) -> int: ...
    @property
    def minor(self) -> int: ...
    @property
    def patch(self) -> int: ...

    def __str__(self) -> str: ...
    def as_tuple(self) -> tuple[int, int, int]: ...
    def upper_compat_bound(self) -> str: ...


def series_line(ver: VersionLike) -> str:
    return f"{ver.major}.{ver.minor}.x"


def series_base(ver: VersionLike) -> str:
    return f"{ver.major}.{ver.minor}.0" if ver.major == 0 else f"{ver.major}.0.0"


@dataclass(frozen=True)
class SurfaceRule:
    rel: str
    field: str
    pattern: str
    render: Callable[[VersionLike], str]
    expected_count: int = 1


def _has_linux_cuda_prebuilt(ver: VersionLike) -> bool:
    return ver.as_tuple() > (0, 3, 0)


def _readme_prebuilt_platforms(ver: VersionLike) -> str:
    if _has_linux_cuda_prebuilt(ver):
        return (
            "macOS Metal, Linux x86_64 CUDA 12/`-nocuda`, Linux aarch64 `-nocuda`, "
            "and Windows x64 CUDA/`-nocuda` archives"
        )
    return (
        "macOS Metal, Linux `-nocuda`, and Windows x64 CUDA/`-nocuda` archives; "
        "Linux x86_64 CUDA 12 archives land in the next release"
    )


def _llms_lead_platforms(ver: VersionLike) -> str:
    if _has_linux_cuda_prebuilt(ver):
        return (
            "prebuilt macOS Metal, Linux x86_64 CUDA 12/nocuda, Linux aarch64 nocuda, "
            "and Windows x64 CUDA/nocuda archives"
        )
    return "prebuilt macOS Metal, Linux nocuda, and Windows x64 CUDA/nocuda archives"


def _llms_release_link_platforms(ver: VersionLike) -> str:
    if _has_linux_cuda_prebuilt(ver):
        return (
            "prebuilt macOS arm64 Metal, Linux x86_64 CUDA 12/nocuda, Linux arm64 nocuda, "
            "and Windows x64 CUDA/nocuda archives with SHA256SUMS.txt and CycloneDX SBOM"
        )
    return (
        "prebuilt macOS arm64 Metal, Linux x86_64/arm64 nocuda, "
        "and Windows x64 CUDA/nocuda archives with SHA256SUMS.txt"
    )


SURFACE_RULES: tuple[SurfaceRule, ...] = (
    SurfaceRule(
        "README.md",
        "header release badge & tag URL",
        r'(<sub>v)\d+\.\d+\.\d+( · <a href="https://crates\.io/crates/erallm">crates\.io</a> · '
        r'<a href="https://pypi\.org/project/erallm/">PyPI</a> · '
        r'<a href="https://github\.com/erallm/erallm/releases/tag/v)\d+\.\d+\.\d+(">prebuilt binaries</a>)',
        lambda v: rf"\g<1>{v}\g<2>{v}\g<3>",
    ),
    SurfaceRule(
        "README.md",
        "quickstart install comment version",
        r"(cargo install --locked erallm[ \t]+# macOS, Metal on by default \(or download v)\d+\.\d+\.\d+( binaries\))",
        lambda v: rf"\g<1>{v}\g<2>",
    ),
    SurfaceRule(
        "README.md",
        "quickstart tarball tag link and platform matrix",
        r"(prebuilt `v)\d+\.\d+\.\d+(` tarballs on \[Releases\]\(https://github\.com/erallm/erallm/releases/tag/v)\d+\.\d+\.\d+(\) ship )[^)]+?(; see \[docs/windows-cuda\.md\]\(docs/windows-cuda\.md\)\))",
        lambda v: rf"\g<1>{v}\g<2>{v}\g<3>{_readme_prebuilt_platforms(v)}\g<4>",
    ),
    SurfaceRule(
        "README.md",
        "roadmap prebuilt binaries row",
        r"(\| `crates\.io` / `PyPI` packages & `v)\d+\.\d+\.\d+(` prebuilt binaries \| Done \|)",
        lambda v: rf"\g<1>{v}\g<2>",
    ),
    SurfaceRule(
        "website/src/data/metrics.ts",
        "VERSION export",
        r'^(export const VERSION = "v)\d+\.\d+\.\d+(";)$',
        lambda v: rf"\g<1>{v}\g<2>",
    ),
    SurfaceRule(
        "website/public/llms.txt",
        "lead summary version and platform matrix",
        r"(^> .*?\. v)\d+\.\d+\.\d+( is live on GitHub Releases \()[^)]+(\), crates\.io)",
        lambda v: rf"\g<1>{v}\g<2>{_llms_lead_platforms(v)}\g<3>",
    ),
    SurfaceRule(
        "website/public/llms.txt",
        "What's new heading",
        r"^(## What's new in v)\d+\.\d+\.\d+$",
        lambda v: rf"\g<1>{v}",
    ),
    SurfaceRule(
        "website/public/llms.txt",
        "Quick commands install line",
        r"^(Install v)\d+\.\d+\.\d+( \(prebuilt binaries and SHA256SUMS\.txt: "
        r"https://github\.com/erallm/erallm/releases/tag/v)\d+\.\d+\.\d+(\):)$",
        lambda v: rf"\g<1>{v}\g<2>{v}\g<3>",
    ),
    SurfaceRule(
        "website/public/llms.txt",
        "Links Releases entry",
        r"^(- \[Releases \(v)\d+\.\d+\.\d+(\)\]\(https://github\.com/erallm/erallm/releases/tag/v)\d+\.\d+\.\d+(\): )[^\n]+$",
        lambda v: rf"\g<1>{v}\g<2>{v}\g<3>{_llms_release_link_platforms(v)}",
    ),
    SurfaceRule(
        "docs/quickstart.md",
        "erallm --version sample output",
        r"^(erallm )\d+\.\d+\.\d+$",
        lambda v: rf"\g<1>{v}",
    ),
    SurfaceRule(
        "RELEASES.md",
        "Cargo caret compatibility bound",
        r"(Cargo's default caret requirement \(`\^)\d+\.\d+\.\d+(`\) enforces this automatically "
        r"\(`>=)\d+\.\d+\.\d+(, <)\d+\.\d+\.\d+(`\)\.)",
        lambda v: rf"\g<1>{series_base(v)}\g<2>{series_base(v)}\g<3>{v.upper_compat_bound()}\g<4>",
    ),
    SurfaceRule(
        "RELEASES.md",
        "Python pin compatibility bound",
        r"(Internal Python dependencies pin `erallm-format>=)\d+\.\d+\.(?:\d+|x)(,<)\d+\.\d+\.\d+"
        r"(` \(the current lockstep `)\d+\.\d+\.x(` release\); downstream Python users on `0\.x` "
        r"should pin `~=)\d+\.\d+\.\d+(` or `<)\d+\.\d+\.\d+(`\.)",
        lambda v: (
            rf"\g<1>{v}\g<2>{v.upper_compat_bound()}\g<3>{series_line(v)}"
            rf"\g<4>{series_base(v)}\g<5>{v.upper_compat_bound()}\g<6>"
        ),
    ),
    SurfaceRule(
        "RELEASES.md",
        "Supported versions current line",
        r"^(\| `)\d+\.\d+\.x(` \| current \| all \(bugs and security\) \| superseded by `)\d+\.\d+\.\d+(` \|)$",
        lambda v: rf"\g<1>{series_line(v)}\g<2>{v.upper_compat_bound()}\g<3>",
    ),
    SurfaceRule(
        "RELEASES.md",
        "Supported versions unsupported floor",
        r"^(\| `< )\d+\.\d+\.\d+(` \| unsupported \| none \| ended at `)\d+\.\d+\.\d+(` \|)$",
        lambda v: rf"\g<1>{series_base(v)}\g<2>{series_base(v)}\g<3>",
    ),
    SurfaceRule(
        "RELEASES.md",
        "Active deprecations heading",
        r"^(### Active `)\d+\.\d+\.x(` Deprecations)$",
        lambda v: rf"\g<1>{series_line(v)}\g<2>",
    ),
    SurfaceRule(
        "RELEASES.md",
        "Active deprecations removal floor",
        r"(remain deprecated on the `)\d+\.\d+\.x(` line \(removal occurs no earlier than 90 days "
        r"and one full `0\.MINOR` cycle after deprecation warnings landed, i\.e\., `>=)\d+\.\d+\.\d+(`\):)",
        lambda v: rf"\g<1>{series_line(v)}\g<2>{v.upper_compat_bound()}\g<3>",
    ),
)

_UNVERSIONED_BANS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    ("CONTRIBUTING.md", "pinned release tag URL", _TAG_URL_RE),
    ("CONTRIBUTING.md", "hardcoded version tag", re.compile(r"`v\d+\.\d+\.\d+`")),
    ("ROADMAP.md", "pinned release tag URL", _TAG_URL_RE),
    ("ROADMAP.md", "hardcoded live version", re.compile(r"Live at `v\d+\.\d+\.\d+`")),
    ("ROADMAP.md", "hardcoded tarball version", re.compile(r"tarballs \(`v\d+\.\d+\.\d+`\)")),
    ("docs/quickstart.md", "pinned release tag URL", _TAG_URL_RE),
    (
        "docs/quickstart.md",
        "hardcoded intro install version",
        re.compile(r"install `v\d+\.\d+\.\d+`"),
    ),
    (
        "docs/quickstart.md",
        "hardcoded fastest install version",
        re.compile(r"Fastest install \(`v\d+\.\d+\.\d+`\)"),
    ),
)
_CARD_UNVERSIONED_BANS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("pinned release tag URL", _TAG_URL_RE),
    ("hardcoded install version", re.compile(r"Install `erallm` `v\d+\.\d+\.\d+`")),
)


def _apply_rule(text: str, rule: SurfaceRule, ver: VersionLike) -> str:
    label = f"{rule.rel} ({rule.field})"
    if rule.expected_count == 1:
        return replace_once(text, rule.pattern, rule.render(ver), label)
    rx = re.compile(rule.pattern, flags=re.MULTILINE)
    matches = list(rx.finditer(text))
    if len(matches) != rule.expected_count:
        raise ValueError(f"{label}: expected {rule.expected_count} match(es), found {len(matches)}")
    out = text
    repl = rule.render(ver)
    for m in reversed(matches):
        out = out[: m.start()] + m.expand(repl) + out[m.end() :]
    return out


def plan_surface_edits(root: Path, target_ver: VersionLike) -> dict[Path, str]:
    """Compute updated contents for all managed public version surfaces."""
    rules_by_file: dict[str, list[SurfaceRule]] = {rel: [] for rel in MANAGED_SURFACE_FILES}
    for rule in SURFACE_RULES:
        rules_by_file[rule.rel].append(rule)
    planned: dict[Path, str] = {}
    for rel in MANAGED_SURFACE_FILES:
        path = root / rel
        if not path.is_file():
            raise ValueError(f"missing managed version surface `{rel}`")
        txt = path.read_text(encoding="utf-8")
        for rule in rules_by_file[rel]:
            txt = _apply_rule(txt, rule, target_ver)
        planned[path] = txt
    return planned


def check_release_surfaces(root: Path, expected_ver: VersionLike) -> list[str]:
    """Verify all managed and unversioned public surfaces match `expected_ver`."""
    errors: list[str] = []
    rules_by_file: dict[str, list[SurfaceRule]] = {rel: [] for rel in MANAGED_SURFACE_FILES}
    for rule in SURFACE_RULES:
        rules_by_file[rule.rel].append(rule)

    for rel in MANAGED_SURFACE_FILES:
        path = root / rel
        if not path.is_file():
            errors.append(f"missing managed version surface `{rel}`")
            continue
        orig = path.read_text(encoding="utf-8")
        for rule in rules_by_file[rel]:
            try:
                updated = _apply_rule(orig, rule, expected_ver)
            except ValueError as exc:
                errors.append(str(exc))
                continue
            if updated != orig:
                errors.append(
                    f"{rel}: {rule.field} does not match lockstep version `{expected_ver}` "
                    "(run `python3 scripts/release.py prepare` or sync the version surface)"
                )

    releases_path = root / "RELEASES.md"
    if releases_path.is_file():
        rel_txt = releases_path.read_text(encoding="utf-8")
        for m in _PLANNED_VER_RE.finditer(rel_txt):
            parts = tuple(int(p) for p in m.group(1).split("."))
            if parts <= expected_ver.as_tuple():
                errors.append(
                    f"RELEASES.md: expired heading `### Planned \\`v{m.group(1)}\\`` "
                    f"at or below current version `{expected_ver}`"
                )

    for rel in UNVERSIONED_STATIC_FILES:
        path = root / rel
        if not path.is_file():
            errors.append(f"missing unversioned public surface `{rel}`")
            continue
        txt = path.read_text(encoding="utf-8")
        for b_rel, label, pat in _UNVERSIONED_BANS:
            if b_rel == rel and (m := pat.search(txt)):
                errors.append(
                    f"{rel}: {label} `{m.group(0)}` forbidden (use stable `/releases` link)"
                )

    cards_dir = root / "docs/hf_model_cards"
    if not cards_dir.is_dir():
        errors.append("missing `docs/hf_model_cards` directory")
    else:
        cards = sorted(cards_dir.glob("*.md"))
        if not cards:
            errors.append("docs/hf_model_cards: no model cards found")
        for card in cards:
            c_rel = str(card.relative_to(root))
            c_txt = card.read_text(encoding="utf-8")
            for label, pat in _CARD_UNVERSIONED_BANS:
                if m := pat.search(c_txt):
                    errors.append(
                        f"{c_rel}: {label} `{m.group(0)}` forbidden (use stable `/releases` link)"
                    )
    return errors


FetchFn = Callable[[str, float], tuple[int, str]]


def _default_fetch(url: str, timeout: float) -> tuple[int, str]:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "erallm-release-verify/1.0 (+https://github.com/erallm/erallm)",
            "Accept": "application/json, text/plain, text/html, */*",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = int(getattr(resp, "status", 200))
            body = resp.read().decode("utf-8", errors="replace")
            return status, body
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace") if exc.fp else str(exc)
        return int(exc.code), body
    except Exception as exc:
        return 0, str(exc)


def _has_exact_token(body: str, tok: str) -> bool:
    """Match version/URL tokens with strict version boundaries (no `v0.2.1` inside `v0.2.10`)."""
    left = "" if tok.startswith("/") else r"(?<![0-9A-Za-z._-])"
    right = r"(?![0-9A-Za-z_-]|\.\d)"
    return re.search(f"{left}{re.escape(tok)}{right}", body) is not None


def verify_live_release(
    ver: str,
    *,
    timeout: float = 15.0,
    fetch_fn: FetchFn | None = None,
    allow_prerelease: bool = False,
) -> dict[str, Any]:
    """Read-only HTTP verification across GitHub Release, crates.io, PyPI, erallm.dev, and org profile."""
    fetch = fetch_fn or _default_fetch
    tag = f"v{ver}"
    checks: list[dict[str, Any]] = []

    def _rec(surface: str, url: str, ok: bool, detail: str) -> None:
        checks.append({"surface": surface, "url": url, "ok": ok, "detail": detail})

    # 1. GitHub Release tag, publication state, uploaded non-zero assets, and SHA256SUMS.txt integrity
    gh_url = f"https://api.github.com/repos/erallm/erallm/releases/tags/{tag}"
    st, body = fetch(gh_url, timeout)
    expected_assets = release_asset_names(ver)
    if st != 200:
        _rec("github-release", gh_url, False, f"HTTP {st}")
    else:
        try:
            payload = json.loads(body)
            got_tag = payload.get("tag_name")
            is_draft = payload.get("draft")
            is_pre = payload.get("prerelease")
            raw_assets = payload.get("assets", [])
            assets_by_name = {
                a["name"]: a
                for a in raw_assets
                if isinstance(a, dict) and isinstance(a.get("name"), str)
            }
            missing = sorted(expected_assets - set(assets_by_name))
            bad_assets: list[str] = []
            for name in sorted(expected_assets & set(assets_by_name)):
                meta = assets_by_name[name]
                state = meta.get("state")
                size = meta.get("size")
                if state != "uploaded":
                    bad_assets.append(f"{name}(state={state!r})")
                elif not isinstance(size, int) or size <= 0:
                    bad_assets.append(f"{name}(size={size!r})")
            if got_tag != tag:
                _rec("github-release", gh_url, False, f"tag_name `{got_tag}` != `{tag}`")
            elif is_draft is not False:
                _rec("github-release", gh_url, False, f"release draft={is_draft!r} (must be False)")
            elif not allow_prerelease and is_pre is not False:
                _rec(
                    "github-release",
                    gh_url,
                    False,
                    f"release prerelease={is_pre!r} (must be False for promoted release)",
                )
            elif missing:
                _rec("github-release", gh_url, False, f"missing asset(s): {', '.join(missing)}")
            elif bad_assets:
                _rec(
                    "github-release",
                    gh_url,
                    False,
                    f"invalid/incomplete asset(s): {', '.join(bad_assets)}",
                )
            else:
                sums_meta = assets_by_name["SHA256SUMS.txt"]
                sums_url = str(
                    sums_meta.get("browser_download_url")
                    or f"https://github.com/erallm/erallm/releases/download/{tag}/SHA256SUMS.txt"
                )
                s_st, s_body = fetch(sums_url, timeout)
                sums_api_digest = sums_meta.get("digest")
                sums_digest_bad = (
                    isinstance(sums_api_digest, str)
                    and sums_api_digest.startswith("sha256:")
                    and hashlib.sha256(s_body.encode("utf-8")).hexdigest()
                    != sums_api_digest.removeprefix("sha256:").lower()
                )
                if s_st != 200:
                    _rec("github-release", sums_url, False, f"SHA256SUMS.txt HTTP {s_st}")
                elif sums_digest_bad:
                    _rec(
                        "github-release",
                        sums_url,
                        False,
                        "SHA256SUMS.txt raw bytes vs GitHub API digest mismatch",
                    )
                else:
                    sums_map, sums_errs = _parse_checksum_manifest(s_body)
                    required_hashed = expected_assets - {"SHA256SUMS.txt"}
                    missing_hashes = sorted(required_hashed - set(sums_map))
                    digest_mismatches: list[str] = []
                    for name in sorted(required_hashed & set(sums_map)):
                        api_digest = assets_by_name[name].get("digest")
                        if (
                            isinstance(api_digest, str)
                            and api_digest.startswith("sha256:")
                            and api_digest.removeprefix("sha256:").lower() != sums_map[name]
                        ):
                            digest_mismatches.append(name)
                    if sums_errs:
                        _rec("github-release", sums_url, False, "; ".join(sums_errs[:3]))
                    elif missing_hashes:
                        _rec(
                            "github-release",
                            sums_url,
                            False,
                            f"SHA256SUMS.txt missing entries: {', '.join(missing_hashes)}",
                        )
                    elif digest_mismatches:
                        _rec(
                            "github-release",
                            sums_url,
                            False,
                            f"SHA256SUMS.txt vs GitHub digest mismatch: {', '.join(digest_mismatches)}",
                        )
                    else:
                        _rec(
                            "github-release",
                            gh_url,
                            True,
                            f"{tag} published with {len(expected_assets)} verified uploaded assets",
                        )
        except json.JSONDecodeError as exc:
            _rec("github-release", gh_url, False, f"invalid JSON: {exc}")

    # 2. crates.io (all 8 workspace crates)
    for crate in LIVE_CRATES:
        url = f"https://crates.io/api/v1/crates/{crate}/{ver}"
        st, body = fetch(url, timeout)
        if st != 200:
            _rec(f"crates.io:{crate}", url, False, f"HTTP {st}")
            continue
        try:
            v_info = json.loads(body).get("version", {})
            num = v_info.get("num")
            yanked = v_info.get("yanked")
            if num == ver and yanked is False:
                _rec(f"crates.io:{crate}", url, True, f"{ver} live (not yanked)")
            else:
                _rec(f"crates.io:{crate}", url, False, f"num={num!r}, yanked={yanked!r}")
        except (json.JSONDecodeError, AttributeError) as exc:
            _rec(f"crates.io:{crate}", url, False, f"invalid JSON: {exc}")

    # 3. PyPI (all 4 Python packages)
    for pkg in LIVE_PYPI_PACKAGES:
        url = f"https://pypi.org/pypi/{pkg}/{ver}/json"
        st, body = fetch(url, timeout)
        if st != 200:
            _rec(f"pypi:{pkg}", url, False, f"HTTP {st}")
            continue
        try:
            payload = json.loads(body)
            info = payload.get("info", {})
            got_v = info.get("version")
            info_yanked = info.get("yanked")
            files = payload.get("urls")
            if not isinstance(files, list):
                rels = payload.get("releases", {})
                files = rels.get(ver, []) if isinstance(rels, dict) else []
            live_files = [
                f
                for f in files
                if isinstance(f, dict)
                and isinstance(f.get("filename"), str)
                and bool(f["filename"].strip())
                and isinstance(f.get("url"), str)
                and bool(f["url"].strip())
                and f.get("yanked") is False
            ]
            if got_v != ver:
                _rec(f"pypi:{pkg}", url, False, f"version={got_v!r}")
            elif info_yanked is not False:
                _rec(
                    f"pypi:{pkg}", url, False, f"{ver} info.yanked={info_yanked!r} (must be False)"
                )
            elif not live_files:
                _rec(f"pypi:{pkg}", url, False, f"{ver} has no valid non-yanked distribution files")
            else:
                _rec(
                    f"pypi:{pkg}",
                    url,
                    True,
                    f"{ver} live ({len(live_files)} non-yanked file(s))",
                )
        except (json.JSONDecodeError, AttributeError) as exc:
            _rec(f"pypi:{pkg}", url, False, f"invalid JSON: {exc}")

    # 4. Website + llms.txt + sitemap.xml + erallm/.github profile README
    text_targets: tuple[tuple[str, str, tuple[str, ...]], ...] = (
        ("site:home", "https://erallm.dev/", (tag, f"/releases/tag/{tag}")),
        ("site:llms.txt", "https://erallm.dev/llms.txt", (tag, f"/releases/tag/{tag}")),
        ("site:sitemap.xml", "https://erallm.dev/sitemap.xml", ("https://erallm.dev/",)),
        (
            "org:profile-readme",
            "https://raw.githubusercontent.com/erallm/.github/main/profile/README.md",
            (tag,),
        ),
    )
    for surf, url, needles in text_targets:
        st, body = fetch(url, timeout)
        if st != 200:
            _rec(surf, url, False, f"HTTP {st}")
            continue
        missing_toks = [tok for tok in needles if not _has_exact_token(body, tok)]
        if missing_toks:
            _rec(surf, url, False, f"missing token(s): {', '.join(missing_toks)}")
        else:
            _rec(surf, url, True, f"matched {', '.join(needles)}")

    return {
        "version": ver,
        "tag": tag,
        "checked_at": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ok": all(c["ok"] for c in checks),
        "checks": checks,
    }
