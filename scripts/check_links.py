#!/usr/bin/env python3
"""Offline local Markdown link checker for EraLLM docs (Python 3.11+ stdlib).

Checks relative file links and heading anchors across tracked Markdown documents.
Usage:
  python3 scripts/check_links.py [REPO]
  python3 scripts/check_links.py --self-test [REPO]
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
import urllib.parse
from pathlib import Path

SKIP_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "target",
        "__pycache__",
        ".agents",
        ".judge",
        "node_modules",
        ".void",
        "dist",
        ".cloudflare",
    }
)
LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
HEADING_RE = re.compile(r"^#{1,6}\s+(.+?)\s*$", re.MULTILINE)
FENCE_RE = re.compile(r"^```.*?^```", re.MULTILINE | re.DOTALL)


def _slugify_heading(text: str) -> str:
    # GitHub-style heading slug approximation.
    cleaned = re.sub(r"`([^`]*)`", r"\1", text)
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)
    cleaned = cleaned.strip().lower()
    cleaned = re.sub(r"[^\w\s-]", "", cleaned)
    cleaned = re.sub(r"\s+", "-", cleaned)
    return cleaned


def _extract_anchors(text: str) -> set[str]:
    stripped = FENCE_RE.sub("", text)
    counts: dict[str, int] = {}
    anchors: set[str] = set()
    for m in HEADING_RE.finditer(stripped):
        base = _slugify_heading(m.group(1))
        if not base:
            continue
        idx = counts.get(base, 0)
        counts[base] = idx + 1
        anchors.add(base if idx == 0 else f"{base}-{idx}")
    return anchors


def _iter_md_files(root: Path) -> list[Path]:
    out: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        cur = Path(dirpath)
        for fn in sorted(filenames):
            if fn.endswith(".md"):
                out.append(cur / fn)
    return out


def check_links(root: Path) -> tuple[int, list[str]]:
    md_files = _iter_md_files(root)
    anchor_cache: dict[Path, set[str]] = {}
    errors: list[str] = []
    checked = 0

    for md in md_files:
        rel = str(md.relative_to(root))
        raw = md.read_text(encoding="utf-8", errors="ignore")
        body = FENCE_RE.sub("", raw)
        for m in LINK_RE.finditer(body):
            target = m.group(1).strip()
            if not target or target.startswith("<"):
                target = target.strip("<>")
            # Strip optional markdown link title (`path "title"`).
            target = target.split()[0] if target else ""
            if not target or target.startswith(("http://", "https://", "mailto:", "tel:")):
                continue
            checked += 1
            path_part, _, frag = target.partition("#")
            path_part = urllib.parse.unquote(path_part)
            if not path_part:
                dest = md
            elif path_part.startswith("/"):
                dest = (root / path_part.lstrip("/")).resolve()
            else:
                dest = (md.parent / path_part).resolve()
            try:
                dest.relative_to(root.resolve())
            except ValueError:
                errors.append(f"{rel}: link `{target}` escapes repository root")
                continue
            if not dest.exists():
                errors.append(f"{rel}: broken local link `{target}`")
                continue
            if frag and dest.is_file() and dest.suffix == ".md":
                if dest not in anchor_cache:
                    anchor_cache[dest] = _extract_anchors(
                        dest.read_text(encoding="utf-8", errors="ignore")
                    )
                norm_frag = urllib.parse.unquote(frag).lower()
                if norm_frag not in anchor_cache[dest]:
                    errors.append(f"{rel}: broken anchor `#{frag}` in `{dest.relative_to(root)}`")
    return checked, errors


def run_self_test(root: Path) -> int:
    work = root / "target/ref_audit/check_links_selftest"
    if work.exists():
        shutil.rmtree(work)
    (work / "docs").mkdir(parents=True)
    (work / "docs/target.md").write_text("# Target Doc\n\n## Details\n", encoding="utf-8")
    (work / "README.md").write_text(
        "# Home\nSee [target](docs/target.md#details) and [ext](https://example.com).\n",
        encoding="utf-8",
    )
    n_ok, errs_ok = check_links(work)
    assert n_ok == 1 and not errs_ok, f"expected clean check, got {errs_ok}"

    (work / "README.md").write_text("[bad](docs/missing.md)\n", encoding="utf-8")
    _, errs_bad = check_links(work)
    assert errs_bad and "missing.md" in errs_bad[0]

    (work / "README.md").write_text("[bad-frag](docs/target.md#nope)\n", encoding="utf-8")
    _, errs_frag = check_links(work)
    assert errs_frag and "#nope" in errs_frag[0]

    shutil.rmtree(work)
    print("[check-links] ok: self-test passed (3/3 scenarios)")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Offline local Markdown link checker")
    p.add_argument("repo", nargs="?", default=".")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)
    root = Path(args.repo).resolve()
    if args.self_test:
        return run_self_test(root)
    checked, errors = check_links(root)
    for err in errors:
        print(f"  FAIL: {err}", file=sys.stderr)
    status = "FAIL" if errors else "ok"
    print(f"[check-links] {status}: {checked} local link(s) checked ({len(errors)} violation(s))")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
