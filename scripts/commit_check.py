#!/usr/bin/env python3
"""Conventional Commits, PR title/body, and privacy checker (Python 3.11+ stdlib).

Modes:
  --msg-file <path>      Validate a git commit message file (commit-msg hook).
  --title <text>         Validate a PR title (becomes squash commit subject on main).
  --pr-body-file <path>  Validate a PR description is non-empty and privacy-clean.
  --range <base..head>   Validate commit subjects in a git revision range.
  --self-test            Verify synthetic valid and invalid inputs behave as expected.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

ALLOWED_TYPES = frozenset(
    {
        "feat",
        "fix",
        "docs",
        "perf",
        "refactor",
        "test",
        "build",
        "ci",
        "chore",
        "revert",
    }
)

ALLOWED_SCOPES = frozenset(
    {
        "format",
        "quant",
        "runtime",
        "eval",
        "website",
        "ci",
        "docs",
        "release",
        "oss",
        "deps",
        "deps-dev",
        "scripts",
        "security",
        "bench",
    }
)

MAX_HEADER_LEN = 100
MAX_BOT_HEADER_LEN = 200
HEADER_RE = re.compile(
    r"^(?P<type>[a-z]+)(?:\((?P<scope>[a-z0-9-]+)\))?(?P<breaking>!)?:\s(?P<summary>.+)$"
)
WIP_RE = re.compile(
    r"^(?:(?:wip|fixup!|squash!)(?:\b.*)?|(?:tmp|temp|asdf|test(?:\s+commit)?|update|misc))$",
    re.IGNORECASE,
)
HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)

# Structural privacy / banned-term patterns (constructed piecewise to avoid self-matching).
_OCT = r"(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])"
_RFC1918_RE = re.compile(
    r"(?<![0-9.])(?:"
    + r"10\."
    + _OCT
    + r"\."
    + _OCT
    + r"\."
    + _OCT
    + r"|172\.(?:1[6-9]|2[0-9]|3[01])\."
    + _OCT
    + r"\."
    + _OCT
    + r"|192\.168\."
    + _OCT
    + r"\."
    + _OCT
    + r")(?!(?:\.[0-9]|[0-9]))",
    re.ASCII,
)
STRUCTURAL_PRIVACY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("host-user-path", re.compile(r"/" + r"Users/[A-Za-z0-9._-]+/")),
    ("host-home-path", re.compile(r"/" + r"home/[A-Za-z0-9._-]+/")),
    ("host-mnt-path", re.compile(r"/" + r"mnt/[A-Za-z0-9._-]+/")),
    ("file-uri", re.compile(r"fi" + r"le://")),
    ("t3-scratch", re.compile(r"\.t" + r"3/")),
    ("lan-host", re.compile(r"\b[a-z0-9-]+\.la" + r"n\b")),
    ("rfc1918-ip", _RFC1918_RE),
)
PUBLIC_CODENAME_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:"
    + r"Q3"
    + r"8_[A-Za-z0-9_]+"
    + r"|wa"
    + r"ve[0-9]+"
    + r"|st"
    + r"age-b"
    + r"|v2_"
    + r"high|v2_"
    + r"compact"
    + r"|Ti"
    + r"er [AB]"
    + r"|ev"
    + r"orun|ev"
    + r"ostack|sp"
    + r"ec1|q"
    + r"4c"
    + r")(?![A-Za-z0-9])",
    re.IGNORECASE,
)
PRIVACY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    *STRUCTURAL_PRIVACY_PATTERNS,
    ("internal-codename", PUBLIC_CODENAME_RE),
    (
        "personal-email",
        re.compile(
            r"\b[A-Za-z0-9._%+-]+@(?:"
            + r"out"
            + r"look\.com|gm"
            + r"ail\.com|ic"
            + r"loud\.com|qq\.com|163\.com|hotmail\.com"
            + r")\b",
            re.IGNORECASE,
        ),
    ),
)

BOT_AUTHORS = frozenset({"dependabot[bot]", "app/dependabot"})


def scan_privacy(text: str, label: str) -> list[str]:
    errors: list[str] = []
    for kind, pat in PRIVACY_PATTERNS:
        m = pat.search(text)
        if m:
            errors.append(f"{label}: privacy/policy violation ({kind}): `{m.group(0)}`")
    return errors


def validate_header(
    header: str, *, allow_merge: bool = False, label: str = "header", author: str = ""
) -> list[str]:
    errors: list[str] = []
    line = header.strip()
    if not line:
        return [f"{label}: empty commit subject"]
    if allow_merge and (line.startswith("Merge ") or line.startswith('Revert "')):
        return scan_privacy(line, label)
    max_len = MAX_BOT_HEADER_LEN if author in BOT_AUTHORS else MAX_HEADER_LEN
    if len(line) > max_len:
        errors.append(f"{label}: length {len(line)} exceeds max {max_len} chars")
    m = HEADER_RE.match(line)
    if not m:
        types = "|".join(sorted(ALLOWED_TYPES))
        scopes = "|".join(sorted(ALLOWED_SCOPES))
        errors.append(
            f"{label}: must follow Conventional Commits `<type>(<scope>): <summary>` "
            f"(types: {types}; optional scopes: {scopes})"
        )
        errors.extend(scan_privacy(line, label))
        return errors
    ctype = m.group("type")
    scope = m.group("scope")
    summary = m.group("summary").strip()
    if ctype not in ALLOWED_TYPES:
        errors.append(
            f"{label}: unsupported type `{ctype}` (allowed: {', '.join(sorted(ALLOWED_TYPES))})"
        )
    if scope is not None and scope not in ALLOWED_SCOPES:
        errors.append(
            f"{label}: unsupported scope `{scope}` (allowed: {', '.join(sorted(ALLOWED_SCOPES))})"
        )
    if len(summary) < 4:
        errors.append(f"{label}: summary `{summary}` is too short (min 4 chars)")
    if summary.endswith("."):
        errors.append(f"{label}: summary must not end with a trailing period")
    if WIP_RE.match(summary):
        errors.append(f"{label}: placeholder or WIP summary `{summary}` is not allowed")
    errors.extend(scan_privacy(line, label))
    return errors


def validate_commit_message(
    raw: str, *, allow_merge: bool = True, label: str = "commit-msg", author: str = ""
) -> list[str]:
    lines = [ln for ln in raw.splitlines() if not ln.startswith("#")]
    while lines and not lines[0].strip():
        lines.pop(0)
    if not lines:
        return [f"{label}: commit message is empty"]
    errors = validate_header(lines[0], allow_merge=allow_merge, label=label, author=author)
    if len(lines) > 1 and lines[1].strip():
        errors.append(f"{label}: second line must be blank between subject and body")
    errors.extend(scan_privacy("\n".join(lines[1:]), f"{label} body"))
    return errors


def validate_pr_body(raw: str, *, author: str = "") -> list[str]:
    if author in BOT_AUTHORS:
        return scan_privacy(raw, "pr-body")
    errors = scan_privacy(raw, "pr-body")
    cleaned = HTML_COMMENT_RE.sub("", raw)
    meaningful: list[str] = []
    for ln in cleaned.splitlines():
        s = ln.strip()
        if not s:
            continue
        if s.startswith("#") or s.startswith("```"):
            continue
        if re.match(r"^-\s*\[[ xX]\]\s*", s):
            continue
        meaningful.append(s)
    if not meaningful:
        errors.append(
            "pr-body: please include a brief non-empty summary describing what changed and why"
        )
    return errors


def validate_git_range(rev_range: str) -> list[str]:
    proc = subprocess.run(
        ["git", "log", "--format=%H%x1f%an%x1f%B%x1e", rev_range],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return [f"git log failed for `{rev_range}`: {proc.stderr.strip()}"]
    errors: list[str] = []
    for entry in proc.stdout.split("\x1e"):
        entry = entry.strip()
        if not entry or entry.count("\x1f") < 2:
            continue
        sha, author, body = entry.split("\x1f", 2)
        errors.extend(
            validate_commit_message(
                body, allow_merge=True, label=f"commit {sha[:8]}", author=author.strip()
            )
        )
    return errors


def run_self_test() -> int:
    good_headers = [
        "feat(runtime): add streaming usage token counts",
        "fix(format)!: reject truncated Q4PLES1 shard headers",
        "docs(website): update two-step hf download command",
        "build(deps): bump actions/checkout from 4.3.1 to 7.0.1",
        "chore: sync workspace lockfiles",
    ]
    for h in good_headers:
        errs = validate_header(h)
        assert not errs, f"expected valid header `{h}`, got {errs}"

    bad_headers = [
        "added new stuff",
        "foo(runtime): unsupported type",
        "fix(unknown): unsupported scope",
        "fix(runtime): ends with period.",
        "chore(ci): wip",
        "fix(runtime): leak " + "/" + "Users/alice/repo",
        "fix(docs): leak foo@" + "gm" + "ail.com",
        "fix(quant): leak " + "ev" + "orun internal note",
    ]
    for h in bad_headers:
        errs = validate_header(h)
        assert errs, f"expected invalid header `{h}` to be rejected"

    bot_sha_header = "build(deps): bump dtolnay/rust-toolchain from " + "a" * 40 + " to " + "b" * 40
    assert not validate_header(bot_sha_header, author="dependabot[bot]")
    assert validate_header(bot_sha_header, author="alice")

    assert not validate_pr_body("## Summary\n\nFix bounds check on empty manifest.\n")
    assert validate_pr_body("## Summary\n\n<!-- placeholder only -->\n- [ ] item\n")
    assert not validate_pr_body("", author="dependabot[bot]")
    print("[commit-check] ok: self-test passed (5 valid, 8 invalid, 2 bot-len, 3 PR body checks)")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="EraLLM commit & PR format/privacy checker")
    p.add_argument("--msg-file", type=Path, help="Commit message file path (commit-msg hook)")
    p.add_argument("--title", help="PR title string to validate")
    p.add_argument("--pr-body-file", type=Path, help="File containing PR body text")
    p.add_argument("--pr-body-env", help="Environment variable name holding PR body text")
    p.add_argument("--range", dest="rev_range", help="Git revision range <base>..<head>")
    p.add_argument("--author", default="", help="PR author login (for bot exemption)")
    p.add_argument("--self-test", action="store_true", help="Run built-in synthetic tests")
    args = p.parse_args(argv)

    if args.self_test:
        return run_self_test()

    errors: list[str] = []
    ran = False
    if args.msg_file is not None:
        ran = True
        errors.extend(validate_commit_message(args.msg_file.read_text(encoding="utf-8")))
    if args.title is not None:
        ran = True
        errors.extend(
            validate_header(args.title, allow_merge=False, label="pr-title", author=args.author)
        )
    if args.pr_body_file is not None:
        ran = True
        errors.extend(
            validate_pr_body(args.pr_body_file.read_text(encoding="utf-8"), author=args.author)
        )
    if args.pr_body_env is not None:
        ran = True
        errors.extend(validate_pr_body(os.environ.get(args.pr_body_env, ""), author=args.author))
    if args.rev_range is not None:
        ran = True
        errors.extend(validate_git_range(args.rev_range))

    if not ran:
        p.print_help()
        return 2

    for err in errors:
        print(f"  FAIL: {err}", file=sys.stderr)
    if errors:
        print(f"[commit-check] FAIL: {len(errors)} violation(s)", file=sys.stderr)
        return 1
    print("[commit-check] ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
