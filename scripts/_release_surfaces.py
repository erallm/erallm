"""Single-source managed public version surfaces & live release verification (Python 3.11+ stdlib).

Shared by `scripts/release.py` across `check`, `prepare`, `prepare --dry-run`, `check-pr`,
and `verify-live`. Every managed surface derives its exact version and support-line bounds
from `Cargo.toml` `[workspace.package].version`.
"""

from __future__ import annotations

import datetime as dt
import json
import re
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from _release_parsers import replace_once
from release_integrity import (
    inspect_device_gate_receipts as inspect_device_gate_receipts,
)
from release_integrity import (
    release_archive_names as release_archive_names,
)
from release_integrity import (
    release_asset_names as release_asset_names,
)
from release_integrity import (
    verify_live_release_device_receipts,
    verify_release_sums_and_assets,
)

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


def verify_device_gate_receipts(
    root: Path, ver: str, *, expected_sha: str = "", tag_root: Path | None = None
) -> tuple[bool, list[str]]:
    """Verify ADR-0005 / ADR-0007 RTX 4090 (CUDA) and Apple Silicon (Metal) device gate receipts."""
    info = inspect_device_gate_receipts(root, ver, expected_sha=expected_sha, tag_root=tag_root)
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


def _website_release_platforms(ver: VersionLike) -> str:
    if _has_linux_cuda_prebuilt(ver):
        return (
            "macOS Metal, Linux x86_64 CUDA 12/nocuda, Linux aarch64 nocuda, "
            "and Windows x64 CUDA/nocuda"
        )
    return "macOS Metal, Linux nocuda, and Windows x64 CUDA/nocuda"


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
        "website/src/data/metrics.ts",
        "RELEASE_PLATFORMS export",
        r'^(export const RELEASE_PLATFORMS = ")[^"]+(";)$',
        lambda v: rf"\g<1>{_website_release_platforms(v)}\g<2>",
    ),
    SurfaceRule(
        "website/public/llms.txt",
        "lead summary version and platform matrix",
        r"(^> .*?\. v)\d+\.\d+\.\d+( is live on GitHub Releases \()[^)]+(\), crates\.io)",
        lambda v: rf"\g<1>{v}\g<2>{_llms_lead_platforms(v)}\g<3>",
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
    expected_sums_sha256: str = "",
) -> dict[str, Any]:
    """Read-only HTTP verification across GitHub Release, crates.io, PyPI, erallm.dev, and org profile."""
    fetch = fetch_fn or _default_fetch
    tag = f"v{ver}"
    checks: list[dict[str, Any]] = []

    def _rec(surface: str, url: str, ok: bool, detail: str) -> None:
        checks.append({"surface": surface, "url": url, "ok": ok, "detail": detail})

    # 1. GitHub Release tag, publication state, uploaded non-zero assets, and authenticated digests
    gh_url = f"https://api.github.com/repos/erallm/erallm/releases/tags/{tag}"
    st, body = fetch(gh_url, timeout)
    if st != 200:
        _rec("github-release", gh_url, False, f"HTTP {st}")
    else:
        try:
            payload = json.loads(body)
            fetch_bytes = None
            if fetch_fn is not None:

                def _adapt_fetch_bytes(
                    url: str, _headers: dict[str, str], req_timeout: float
                ) -> tuple[int, bytes]:
                    r_st, r_body = fetch_fn(url, req_timeout)
                    raw = r_body.encode("utf-8") if isinstance(r_body, str) else bytes(r_body)
                    return r_st, raw

                fetch_bytes = _adapt_fetch_bytes

            ok, detail, _verified = verify_release_sums_and_assets(
                payload,
                ver,
                allow_prerelease=allow_prerelease,
                timeout=timeout,
                expected_sums_sha256=expected_sums_sha256,
                fetch_bytes=fetch_bytes,
            )
            _rec("github-release", gh_url, ok, detail)
            r_ok, r_detail = verify_live_release_device_receipts(
                payload,
                ver,
                allow_prerelease=allow_prerelease,
                timeout=timeout,
                fetch_bytes=fetch_bytes,
            )
            _rec("github-release-receipts", gh_url, r_ok, r_detail)
        except json.JSONDecodeError as exc:
            _rec("github-release", gh_url, False, f"invalid JSON: {exc}")
            _rec("github-release-receipts", gh_url, False, f"invalid JSON: {exc}")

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
