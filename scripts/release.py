#!/usr/bin/env python3
"""EraLLM lockstep version & changeset manager (Python 3.11+ stdlib only).

Subcommands:
  check      Verify all Rust/Python/CITATION.cff version anchors match + validate `.changesets/`.
  status     Show current lockstep version, pending changesets, and computed next SemVer.
  check-pr   Verify code-changing PRs include a `.changesets/*.md` entry (exempt paths auto-pass).
  new        Create a new `.changesets/<slug>.md` fragment.
  prepare    Atomically bump lockstep versions, fold `.changesets/` into `CHANGELOG.md`,
             remove consumed fragments, and refresh `Cargo.lock` + `uv.lock`.
  self-test  Run synthetic end-to-end verification in a disposable directory.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import subprocess
import sys
import tempfile
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from commit_check import ALLOWED_SCOPES, BOT_AUTHORS, scan_privacy

SEMVER_RE = re.compile(r"^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$")
ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
BUMP_LEVELS = ("none", "patch", "minor")
CATEGORIES = ("added", "changed", "fixed", "deprecated", "removed", "security")
FRONTMATTER_KEYS = frozenset({"bump", "category", "breaking", "scopes", "scope"})

INTERNAL_CRATES = (
    "erallm-format",
    "erallm-runtime",
    "erallm-assets",
    "erallm-tokenizer",
    "erallm-metal",
    "erallm-cuda",
    "erallm-server",
)
# (pyproject_rel, ((optional_extra_or_None, pkg_name), ...))
PYPROJECT_PIN_SPECS: tuple[tuple[str, tuple[tuple[str | None, str], ...]], ...] = (
    ("pyproject.toml", ()),
    ("format/python/pyproject.toml", ()),
    ("quant/pyproject.toml", ((None, "erallm-format"),)),
    ("eval/pyproject.toml", ((None, "erallm-format"),)),
    (
        "python/erallm/pyproject.toml",
        (
            (None, "erallm-format"),
            (None, "erallm-quant"),
            ("torch", "erallm-quant[torch]"),
            ("eval", "erallm-eval"),
        ),
    ),
)
PYPROJECT_FILES = tuple(rel for rel, _ in PYPROJECT_PIN_SPECS)
INIT_VERSION_FILES = (
    "format/python/src/erallm_format/__init__.py",
    "quant/src/erallm_quant/__init__.py",
    "eval/src/erallm_eval/__init__.py",
    "python/erallm/src/erallm/__init__.py",
)

CODE_TRIGGER_PREFIXES = ("format/", "quant/", "runtime/", "eval/", "python/")
CODE_TRIGGER_FILES = frozenset(
    {"Cargo.toml", "Cargo.lock", "pyproject.toml", "uv.lock", "rust-toolchain.toml", "deny.toml"}
)
SKIP_LABELS = frozenset({"skip-changelog", "skip-changeset"})
SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]{1,63}$")


@dataclass(frozen=True)
class SemVer:
    major: int
    minor: int
    patch: int

    @classmethod
    def parse(cls, raw: str) -> SemVer:
        m = SEMVER_RE.match(raw.strip())
        if not m:
            raise ValueError(f"invalid SemVer `{raw}` (expected MAJOR.MINOR.PATCH)")
        return cls(int(m.group(1)), int(m.group(2)), int(m.group(3)))

    def __str__(self) -> str:
        return f"{self.major}.{self.minor}.{self.patch}"

    def as_tuple(self) -> tuple[int, int, int]:
        return (self.major, self.minor, self.patch)

    def upper_compat_bound(self) -> str:
        return f"0.{self.minor + 1}.0" if self.major == 0 else f"{self.major + 1}.0.0"

    def bump(self, level: str, *, breaking: bool = False) -> SemVer:
        if breaking:
            return SemVer(0, self.minor + 1, 0) if self.major == 0 else SemVer(self.major + 1, 0, 0)
        if level == "minor":
            return SemVer(self.major, self.minor + 1, 0)
        if level == "patch":
            return SemVer(self.major, self.minor, self.patch + 1)
        return self


@dataclass(frozen=True)
class Changeset:
    path: Path
    bump: str
    category: str
    breaking: bool
    scopes: tuple[str, ...]
    summary: str


def _parse_frontmatter_lines(lines: list[str], rel: str) -> dict[str, object]:
    meta: dict[str, object] = {}
    for raw in lines:
        ln = raw.split("#", 1)[0].strip()
        if not ln:
            continue
        if ":" not in ln:
            raise ValueError(f"{rel}: malformed frontmatter line `{raw}`")
        key, val = (p.strip() for p in ln.split(":", 1))
        if val.startswith("[") and val.endswith("]"):
            inner = val[1:-1].strip()
            items = [x.strip().strip("\"'") for x in inner.split(",") if x.strip()] if inner else []
            meta[key] = items
        elif val.lower() in ("true", "false"):
            meta[key] = val.lower() == "true"
        else:
            meta[key] = val.strip("\"'")
    return meta


def parse_changeset_text(text: str, rel: str, path: Path) -> Changeset:
    lines = text.splitlines()
    if len(lines) < 3 or lines[0].strip() != "---":
        raise ValueError(f"{rel}: missing YAML frontmatter (`---`)")
    end_idx = next((i for i in range(1, len(lines)) if lines[i].strip() == "---"), -1)
    if end_idx == -1:
        raise ValueError(f"{rel}: unterminated YAML frontmatter (`---`)")
    meta = _parse_frontmatter_lines(lines[1:end_idx], rel)
    unknown_keys = sorted(set(meta) - FRONTMATTER_KEYS)
    if unknown_keys:
        raise ValueError(f"{rel}: unknown frontmatter key(s): {', '.join(unknown_keys)}")
    bump = str(meta.get("bump", "")).strip()
    if bump not in BUMP_LEVELS:
        raise ValueError(f"{rel}: `bump` must be one of {BUMP_LEVELS}, got `{bump}`")
    category = str(meta.get("category", "")).strip()
    if category not in CATEGORIES:
        raise ValueError(f"{rel}: `category` must be one of {CATEGORIES}, got `{category}`")
    breaking_raw = meta.get("breaking", False)
    if not isinstance(breaking_raw, bool):
        raise ValueError(f"{rel}: `breaking` must be true or false")
    scopes_raw = meta.get("scopes", meta.get("scope", []))
    if isinstance(scopes_raw, str):
        scopes = (scopes_raw,) if scopes_raw else ()
    elif isinstance(scopes_raw, list):
        scopes = tuple(str(x) for x in scopes_raw)
    else:
        raise ValueError(f"{rel}: `scopes` must be a list or string")
    for sc in scopes:
        if sc not in ALLOWED_SCOPES:
            raise ValueError(f"{rel}: unsupported scope `{sc}`")
    body = " ".join(ln.strip() for ln in lines[end_idx + 1 :] if ln.strip())
    if not body:
        raise ValueError(f"{rel}: changeset summary body must not be empty")
    priv = scan_privacy(body, rel)
    if priv:
        raise ValueError("; ".join(priv))
    return Changeset(path, bump, category, breaking_raw, scopes, body)


def parse_changeset(path: Path, root: Path) -> Changeset:
    return parse_changeset_text(path.read_text(encoding="utf-8"), str(path.relative_to(root)), path)


def load_changesets(root: Path) -> tuple[list[Changeset], list[str]]:
    cs_dir = root / ".changesets"
    if not cs_dir.is_dir():
        return [], []
    items: list[Changeset] = []
    errors: list[str] = []
    for p in sorted(cs_dir.glob("*.md")):
        if p.name == "README.md":
            continue
        if not SLUG_RE.match(p.stem):
            errors.append(f".changesets/{p.name}: filename must be lowercase kebab-case")
            continue
        try:
            items.append(parse_changeset(p, root))
        except ValueError as exc:
            errors.append(str(exc))
    return items, errors


def read_citation_version(path: Path) -> str:
    for ln in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r'^version:\s*["\']?([^"\']+)["\']?\s*$', ln.strip())
        if m:
            return m.group(1).strip()
    raise ValueError(f"{path.name}: missing `version:` field")


def _inspect_repo(
    root: Path, *, expect_tag: str | None = None
) -> tuple[SemVer | None, list[Changeset], list[str]]:
    errors: list[str] = []
    cargo_path = root / "Cargo.toml"
    with cargo_path.open("rb") as fh:
        cargo = tomllib.load(fh)
    ws_ver_raw = str(cargo.get("workspace", {}).get("package", {}).get("version", ""))
    try:
        ws_ver = SemVer.parse(ws_ver_raw)
    except ValueError as exc:
        return None, [], [f"Cargo.toml [workspace.package].version: {exc}"]

    ws_deps = cargo.get("workspace", {}).get("dependencies", {})
    for crate in INTERNAL_CRATES:
        entry = ws_deps.get(crate)
        dep_ver = entry.get("version") if isinstance(entry, dict) else None
        if dep_ver != str(ws_ver):
            errors.append(
                f"Cargo.toml [workspace.dependencies].{crate}: version `{dep_ver}` != `{ws_ver}`"
            )

    upper = ws_ver.upper_compat_bound()
    for rel, pins in PYPROJECT_PIN_SPECS:
        pp_path = root / rel
        if not pp_path.is_file():
            errors.append(f"missing {rel}")
            continue
        with pp_path.open("rb") as fh:
            proj = tomllib.load(fh).get("project", {})
        ver = str(proj.get("version", ""))
        if ver != str(ws_ver):
            errors.append(f"{rel}: [project].version `{ver}` != `{ws_ver}`")
        deps = proj.get("dependencies", [])
        opt_deps = proj.get("optional-dependencies", {})
        for extra, pkg in pins:
            pin = f"{pkg}>={ws_ver},<{upper}"
            target = (
                (opt_deps.get(extra, []) if isinstance(opt_deps, dict) else []) if extra else deps
            )
            if pin not in target:
                loc = f"optional-dependencies.{extra}" if extra else "dependencies"
                errors.append(f"{rel}: {loc} must include `{pin}`")

    for init_rel in INIT_VERSION_FILES:
        init_path = root / init_rel
        if not init_path.is_file():
            errors.append(f"missing {init_rel}")
        elif f'__version__ = "{ws_ver}"' not in init_path.read_text(encoding="utf-8"):
            errors.append(f"{init_rel}: __version__ != `{ws_ver}`")

    cff = root / "CITATION.cff"
    if cff.is_file():
        try:
            cff_ver = read_citation_version(cff)
            if cff_ver != str(ws_ver):
                errors.append(f"CITATION.cff: version `{cff_ver}` != `{ws_ver}`")
        except ValueError as exc:
            errors.append(str(exc))
    else:
        errors.append("missing CITATION.cff")

    changelog = root / "CHANGELOG.md"
    if changelog.is_file():
        cl_txt = changelog.read_text(encoding="utf-8")
        if "## [Unreleased]" not in cl_txt:
            errors.append("CHANGELOG.md: missing `## [Unreleased]` heading")
        if not re.search(rf"^## \[{re.escape(str(ws_ver))}\]", cl_txt, re.MULTILINE):
            errors.append(f"CHANGELOG.md: missing section heading `## [{ws_ver}]`")
    else:
        errors.append("missing CHANGELOG.md")

    changesets, cs_errors = load_changesets(root)
    errors.extend(cs_errors)

    if expect_tag:
        tag_ver = expect_tag.removeprefix("v")
        if tag_ver != str(ws_ver):
            errors.append(f"tag `{expect_tag}` does not match lockstep version `{ws_ver}`")
        if changesets:
            names = ", ".join(c.path.name for c in changesets)
            errors.append(f"unconsumed changesets remain on release tag `{expect_tag}`: {names}")

    return ws_ver, changesets, errors


def check_repo(root: Path, *, expect_tag: str | None = None) -> tuple[SemVer | None, list[str]]:
    ver, _, errors = _inspect_repo(root, expect_tag=expect_tag)
    return ver, errors


def compute_next_version(current: SemVer, changesets: list[Changeset]) -> SemVer | None:
    if any(c.breaking for c in changesets):
        return current.bump("minor", breaking=True)
    if any(c.bump == "minor" for c in changesets):
        return current.bump("minor")
    if any(c.bump == "patch" for c in changesets):
        return current.bump("patch")
    return None


def _replace_once(text: str, pattern: str, repl: str, label: str) -> str:
    updated, n = re.subn(pattern, repl, text, flags=re.MULTILINE)
    if n != 1:
        raise ValueError(f"{label}: expected 1 match for pattern `{pattern}`, found {n}")
    return updated


def _plan_file_edits(path: Path, edits: list[tuple[str, str, str]]) -> str:
    txt = path.read_text(encoding="utf-8")
    for pat, repl, label in edits:
        txt = _replace_once(txt, pat, repl, label)
    return txt


def _plan_manifest_edits(root: Path, new_ver: SemVer, release_date: str) -> dict[Path, str]:
    ver_s, upper_s = str(new_ver), new_ver.upper_compat_bound()
    v_repl, p_repl = rf"\g<1>{ver_s}\g<2>", rf"\g<1>{ver_s},<{upper_s}\g<2>"
    d_repl = rf"\g<1>{release_date}\g<2>"
    ws_pat = r'(\[workspace\.package\]\nversion\s*=\s*")[^"]+(")'
    cargo_edits = [(ws_pat, v_repl, "Cargo.toml [workspace.package]")]
    for c in INTERNAL_CRATES:
        cargo_edits.append(
            (rf'^({re.escape(c)}\s*=\s*\{{\s*version\s*=\s*")[^"]+(")', v_repl, f"Cargo.toml {c}")
        )
    planned = {root / "Cargo.toml": _plan_file_edits(root / "Cargo.toml", cargo_edits)}
    for rel, pins in PYPROJECT_PIN_SPECS:
        pp_edits = [(r'^(version\s*=\s*")[^"]+(")', v_repl, rel)]
        for _extra, pkg in pins:
            pp_edits.append((rf'("{re.escape(pkg)}>=)[^"]+(",)', p_repl, f"{rel} {pkg} pin"))
        planned[root / rel] = _plan_file_edits(root / rel, pp_edits)
    for init_rel in INIT_VERSION_FILES:
        if (init_path := root / init_rel).is_file():
            planned[init_path] = _plan_file_edits(
                init_path, [(r'^(__version__\s*=\s*")[^"]+(")', v_repl, init_rel)]
            )
    cff_edits = [
        (r'^(version:\s*")[^"]+(")', v_repl, "CITATION.cff version"),
        (r'^(date-released:\s*")[^"]+(")', d_repl, "CITATION.cff date-released"),
    ]
    planned[root / "CITATION.cff"] = _plan_file_edits(root / "CITATION.cff", cff_edits)
    return planned


def _write_planned(planned: dict[Path, str]) -> None:
    for path, content in planned.items():
        path.write_text(content, encoding="utf-8")


def update_manifests(root: Path, new_ver: SemVer, release_date: str) -> None:
    _write_planned(_plan_manifest_edits(root, new_ver, release_date))


def render_changelog_section(
    new_ver: SemVer, release_date: str, changesets: list[Changeset], existing_unreleased: str
) -> str:
    grouped: dict[str, list[str]] = {k: [] for k in CATEGORIES}
    for cs in changesets:
        brk = "**BREAKING:** " if cs.breaking else ""
        scp = f"`{','.join(cs.scopes)}`: " if cs.scopes else ""
        grouped[cs.category].append(f"- {brk}{scp}{cs.summary}")

    blocks: list[str] = [f"## [{new_ver}] - {release_date}"]
    for cat in CATEGORIES:
        if grouped[cat]:
            blocks.append(f"\n### {cat.title()}\n" + "\n".join(grouped[cat]))
    extra = existing_unreleased.strip()
    if extra:
        blocks.append("\n" + extra)
    return "\n".join(blocks).rstrip() + "\n"


def _plan_changelog_edit(
    root: Path, new_ver: SemVer, release_date: str, changesets: list[Changeset]
) -> tuple[Path, str, str]:
    cl_path = root / "CHANGELOG.md"
    txt = cl_path.read_text(encoding="utf-8")
    matches = list(re.finditer(r"^## \[Unreleased\]\s*$", txt, re.MULTILINE))
    if not matches:
        raise ValueError("CHANGELOG.md: missing `## [Unreleased]`")
    if len(matches) != 1:
        raise ValueError(
            f"CHANGELOG.md: expected 1 `## [Unreleased]` heading, found {len(matches)}"
        )
    m = matches[0]
    after_unrel = txt[m.end() :]
    next_sec = re.search(r"^## \[", after_unrel, re.MULTILINE)
    unrel_body = after_unrel[: next_sec.start()] if next_sec else after_unrel
    rest = after_unrel[next_sec.start() :] if next_sec else ""
    section = render_changelog_section(new_ver, release_date, changesets, unrel_body)
    new_txt = txt[: m.end()] + "\n\n" + section + ("\n" + rest if rest else "")
    return cl_path, new_txt, section


def update_changelog(
    root: Path, new_ver: SemVer, release_date: str, changesets: list[Changeset]
) -> str:
    cl_path, new_txt, section = _plan_changelog_edit(root, new_ver, release_date, changesets)
    cl_path.write_text(new_txt, encoding="utf-8")
    return section


def _err(msg: str, code: int = 1) -> int:
    print(msg, file=sys.stderr)
    return code


def _fail_errors(errors: list[str], footer: str = "") -> int:
    for err in errors:
        print(f"  FAIL: {err}", file=sys.stderr)
    if footer:
        print(footer, file=sys.stderr)
    return 1


def cmd_check(args: argparse.Namespace) -> int:
    root = Path(args.repo).resolve()
    ver, changesets, errors = _inspect_repo(root, expect_tag=args.expect_tag)
    if errors:
        return _fail_errors(errors, f"[release-check] FAIL: {len(errors)} violation(s)")
    print(f"[release-check] ok: lockstep version {ver}, {len(changesets)} valid changeset(s)")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    root = Path(args.repo).resolve()
    ver, changesets, errors = _inspect_repo(root)
    if errors or ver is None:
        return _fail_errors(errors)
    nxt = compute_next_version(ver, changesets)
    if args.json:
        payload = {
            "current_version": str(ver),
            "next_version": str(nxt) if nxt else None,
            "pending_changesets": [
                {
                    "file": c.path.name,
                    "bump": c.bump,
                    "category": c.category,
                    "breaking": c.breaking,
                    "scopes": list(c.scopes),
                    "summary": c.summary,
                }
                for c in changesets
            ],
        }
        print(json.dumps(payload, indent=2))
    else:
        print(f"Current version: {ver}\nPending changesets: {len(changesets)}")
        for c in changesets:
            tag = f"{c.bump}/{c.category}" + ("/BREAKING" if c.breaking else "")
            print(f"  - {c.path.name} [{tag}]: {c.summary}")
        print(f"Computed next version: {nxt or '(no bump pending)'}")
    return 0


def _changed_files_from_git(
    root: Path, base: str, head: str, *, diff_filter: str = ""
) -> list[str]:
    extra = [f"--diff-filter={diff_filter}"] if diff_filter else []
    last_err = ""
    for diff_args in ([f"{base}...{head}"], [base, head]):
        proc = subprocess.run(
            ["git", "-C", str(root), "diff", "--name-only", *extra, *diff_args],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            return [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        last_err = proc.stderr.strip()
    raise RuntimeError(f"git diff failed: {last_err}")


def is_code_trigger_path(rel: str) -> bool:
    return rel in CODE_TRIGGER_FILES or any(rel.startswith(p) for p in CODE_TRIGGER_PREFIXES)


def cmd_check_pr(args: argparse.Namespace) -> int:
    root = Path(args.repo).resolve()
    labels = {x.strip().lower() for x in args.labels.split(",") if x.strip()}
    if args.author in BOT_AUTHORS or (labels & SKIP_LABELS):
        print(f"[changeset-pr] ok: exempt (author={args.author or 'n/a'}, labels={sorted(labels)})")
        return 0
    if args.changed_files:
        changed = added_or_mod = list(args.changed_files)
    elif args.base and args.head:
        changed = _changed_files_from_git(root, args.base, args.head)
        added_or_mod = _changed_files_from_git(root, args.base, args.head, diff_filter="ACMR")
    else:
        return _err("ERROR: provide --changed-file or --base and --head", 2)
    code_hits = [f for f in changed if is_code_trigger_path(f)]
    if not code_hits:
        print(f"[changeset-pr] ok: {len(changed)} changed file(s), none in code-release paths")
        return 0
    cs_hits = [
        f
        for f in added_or_mod
        if f.startswith(".changesets/") and f.endswith(".md") and f != ".changesets/README.md"
    ]
    if not cs_hits:
        sample = ", ".join(code_hits[:5]) + ("..." if len(code_hits) > 5 else "")
        return _err(
            f"  FAIL: PR modifies release-tracked code ({sample}) without a `.changesets/<slug>.md` "
            "file. Add one with `python3 scripts/release.py new ...` or ask a maintainer to apply "
            "the `skip-changelog` label for internal-only changes."
        )
    for rel in cs_hits:
        p = root / rel
        if len(Path(rel).parts) != 2 or "/" in rel[len(".changesets/") :] or "\\" in rel:
            return _err(f"  FAIL: {rel}: changeset must live directly under .changesets/<slug>.md")
        if not SLUG_RE.match(p.stem):
            return _err(f"  FAIL: {rel}: filename must be lowercase kebab-case")
        if not p.is_file():
            return _err(f"  FAIL: {rel}: changeset file does not exist")
        try:
            parse_changeset(p, root)
        except ValueError as exc:
            return _err(f"  FAIL: {exc}")
    print(
        f"[changeset-pr] ok: found {len(cs_hits)} valid changeset(s) for {len(code_hits)} code file(s)"
    )
    return 0


def cmd_new(args: argparse.Namespace) -> int:
    root = Path(args.repo).resolve()
    if not SLUG_RE.match(args.slug):
        return _err(f"ERROR: slug `{args.slug}` must match lowercase kebab-case [a-z0-9-]", 2)
    out = root / ".changesets" / f"{args.slug}.md"
    if out.exists() and not args.force:
        return _err(f"ERROR: {out} already exists (pass --force to overwrite)")
    scopes_line = f"scopes: [{', '.join(args.scope)}]\n" if args.scope else ""
    breaking_line = "breaking: true\n" if args.breaking else ""
    content = (
        f"---\nbump: {args.bump}\ncategory: {args.category}\n"
        f"{scopes_line}{breaking_line}---\n\n{args.summary.strip()}\n"
    )
    try:
        parse_changeset_text(content, str(out.relative_to(root)), out)
    except ValueError as exc:
        return _err(f"ERROR: {exc}")
    _write_text(out, content)
    print(f"[release-new] created {out.relative_to(root)}")
    return 0


def cmd_prepare(args: argparse.Namespace) -> int:
    root = Path(args.repo).resolve()
    ver, changesets, errors = _inspect_repo(root)
    if errors or ver is None:
        return _fail_errors(errors)
    if args.version:
        try:
            target = SemVer.parse(args.version)
        except ValueError as exc:
            return _err(f"ERROR: {exc}", 2)
        if target.as_tuple() <= ver.as_tuple():
            return _err(f"ERROR: target version {target} must be > current {ver}")
    else:
        computed = compute_next_version(ver, changesets)
        if computed is None:
            return _err("ERROR: no pending bump changesets; pass --version X.Y.Z to override")
        target = computed
    release_date = args.date or dt.date.today().isoformat()
    try:
        if not ISO_DATE_RE.fullmatch(release_date):
            raise ValueError("expected YYYY-MM-DD")
        dt.date.fromisoformat(release_date)
    except ValueError as exc:
        return _err(f"ERROR: invalid --date `{release_date}`: {exc}", 2)
    planned = _plan_manifest_edits(root, target, release_date)
    cl_path, cl_txt, _ = _plan_changelog_edit(root, target, release_date, changesets)
    planned[cl_path] = cl_txt
    if args.dry_run:
        print(
            f"[release-prepare dry-run] {ver} -> {target} ({release_date})\n"
            f"  Would update: Cargo.toml, {', '.join(PYPROJECT_FILES)}, CITATION.cff, CHANGELOG.md\n"
            f"  Would consume {len(changesets)} changeset(s): {[c.path.name for c in changesets]}"
        )
        return 0
    _write_planned(planned)
    for cs in changesets:
        cs.path.unlink()
    if not args.no_lock:
        for cmd in (["cargo", "metadata", "--format-version", "1"], ["uv", "lock"]):
            proc = subprocess.run(cmd, cwd=root, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                return _err(f"ERROR: `{' '.join(cmd)}` failed:\n{proc.stderr}")
    new_ver, post_errs = check_repo(root, expect_tag=f"v{target}")
    if post_errs:
        return _fail_errors(post_errs)
    print(
        f"[release-prepare] ok: bumped {ver} -> {new_ver} ({release_date}), consumed {len(changesets)} changeset(s)"
    )
    return 0


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def cmd_self_test(_: argparse.Namespace) -> int:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / ".changesets").mkdir(parents=True)
        deps = "\n".join(f'{c} = {{ version = "0.1.0", path = "x" }}' for c in INTERNAL_CRATES)
        meta_orig = (
            '[project]\nname = "erallm"\nversion = "0.1.0"\ndependencies = [\n'
            '    "erallm-format>=0.1.0,<0.2.0",\n    "erallm-quant>=0.1.0,<0.2.0",\n]\n'
            '[project.optional-dependencies]\ntorch = [\n    "erallm-quant[torch]>=0.1.0,<0.2.0",\n]\n'
            'eval = [\n    "erallm-eval>=0.1.0,<0.2.0",\n]\n'
        )
        seed_files = {
            "Cargo.toml": f'[workspace.package]\nversion = "0.1.0"\n\n[workspace.dependencies]\n{deps}\n',
            "pyproject.toml": '[project]\nname = "w"\nversion = "0.1.0"\n',
            "format/python/pyproject.toml": '[project]\nname = "erallm-format"\nversion = "0.1.0"\n',
            "quant/pyproject.toml": '[project]\nname = "erallm-quant"\nversion = "0.1.0"\ndependencies = [\n    "erallm-format>=0.1.0,<0.2.0",\n]\n',
            "eval/pyproject.toml": '[project]\nname = "erallm-eval"\nversion = "0.1.0"\ndependencies = [\n    "erallm-format>=0.1.0,<0.2.0",\n]\n',
            "python/erallm/pyproject.toml": meta_orig,
            "CITATION.cff": 'cff-version: 1.2.0\nversion: "0.1.0"\ndate-released: "2026-12-09"\n',
            "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n## [0.1.0] - 2026-12-09\n\n### Added\n- Initial.\n",
            **{init_rel: '__version__ = "0.1.0"\n' for init_rel in INIT_VERSION_FILES},
        }
        for rel, body in seed_files.items():
            _write_text(root / rel, body)

        def _expect_val_err(fn: Callable[[], object], needle: str) -> None:
            try:
                fn()
            except ValueError as exc:
                assert needle in str(exc), exc
            else:
                raise AssertionError(f"expected ValueError ({needle})")

        res = check_repo(root)
        assert len(res) == 2 and res == (SemVer(0, 1, 0), []), res
        pat, rep = r'^(version\s*=\s*")[^"]+(")', r"\g<1>0.1.1\g<2>"
        dup_v = 'version = "0.1.0"\nversion = "0.1.0"\n'
        _expect_val_err(lambda: _replace_once(dup_v, pat, rep, "p"), "found 2")
        _expect_val_err(lambda: _replace_once("x\n", pat, rep, "p"), "found 0")

        meta_pp = root / "python/erallm/pyproject.toml"
        for old, new in (
            ("erallm-eval>=0.1.0,<0.2.0", "erallm-eval>=0.0.1,<0.1.0"),
            ("erallm-quant[torch]>=0.1.0,<0.2.0", "erallm-quant[torch]>=0.0.1,<0.1.0"),
        ):
            meta_pp.write_text(meta_orig.replace(old, new), encoding="utf-8")
            assert check_repo(root)[1], f"expected optional-dep drift failure for {old}"
        meta_pp.write_text(meta_orig, encoding="utf-8")

        def _pr(files: list[str], labels: str = "") -> int:
            argv = ["check-pr", "--repo", str(root), "--labels", labels, "--author", "alice"]
            for f in files:
                argv.extend(["--changed-file", f])
            return main(argv)

        def _new(slug: str, scope: str, summary: str) -> int:
            base = ["new", "--repo", str(root), "--bump", "patch", "--category", "fixed"]
            return main([*base, "--slug", slug, "--scope", scope, "--summary", summary])

        for files, lbl, exp in (
            (["website/pages/index.tsx"], "", 0),
            (["runtime/crates/erallm/src/main.rs"], "", 1),
            (["python/erallm/pyproject.toml"], "", 1),
            (["runtime/crates/erallm/src/main.rs"], "skip-changelog", 0),
            (["format/rust/src/lib.rs", ".changesets/BAD_SLUG.md"], "", 1),
            (["format/rust/src/lib.rs", ".changesets/missing-entry.md"], "", 1),
        ):
            assert _pr(files, lbl) == exp

        nested_cs = root / ".changesets/sub/nested-entry.md"
        _write_text(nested_cs, "---\nbump: patch\ncategory: fixed\n---\n\nNested.\n")
        assert _pr(["format/rust/src/lib.rs", ".changesets/sub/nested-entry.md"]) == 1
        nested_cs.unlink()
        nested_cs.parent.rmdir()

        assert _new("bad-scope", "nonexistent", "Should fail before write.") == 1
        assert not (root / ".changesets/bad-scope.md").exists()

        for fname, body in (
            ("broken-entry.md", "---\nbump: nope\ncategory: fixed\n---\n\nBad.\n"),
            ("unknown-key.md", "---\nbump: patch\narea: format\ncategory: fixed\n---\n\nBad.\n"),
        ):
            bad_cs = root / ".changesets" / fname
            _write_text(bad_cs, body)
            assert _pr(["format/rust/src/lib.rs", f".changesets/{fname}"]) == 1
            bad_cs.unlink()

        assert _new("fix-header-check", "format", "Validate empty shard headers cleanly.") == 0
        assert _pr(["format/rust/src/lib.rs", ".changesets/fix-header-check.md"]) == 0
        insp_ver, insp_cs, insp_errs = _inspect_repo(root)
        assert insp_ver == SemVer(0, 1, 0) and len(insp_cs) == 1 and not insp_errs
        for bad_args in (
            ["--version", "bad-ver"],
            ["--date", "2026-02-30"],
            ["--date", "20261210"],
        ):
            assert main(["prepare", "--repo", str(root), *bad_args, "--dry-run"]) == 2
        tracked = [*seed_files, ".changesets/fix-header-check.md"]
        prep_argv = ["prepare", "--repo", str(root), "--date", "2026-12-10", "--no-lock"]
        for mut_rel, extra_line in (
            ("CITATION.cff", 'version: "0.1.0"\n'),
            ("CHANGELOG.md", "\n## [Unreleased]\n"),
        ):
            mut_path = root / mut_rel
            orig = mut_path.read_text(encoding="utf-8")
            mut_path.write_text(orig + extra_line, encoding="utf-8")
            snap = {rel: (root / rel).read_bytes() for rel in tracked}
            _expect_val_err(lambda: main(prep_argv), "found 2")
            for rel, raw in snap.items():
                assert (root / rel).read_bytes() == raw, f"partial mutation in {rel}"
            mut_path.write_text(orig, encoding="utf-8")
        assert main(prep_argv) == 0
        ver2, errs2 = check_repo(root, expect_tag="v0.1.1")
        assert ver2 == SemVer(0, 1, 1) and not errs2, errs2
        assert "## [0.1.1] - 2026-12-10" in (root / "CHANGELOG.md").read_text(encoding="utf-8")
    print("[release-self-test] ok: lockstep, optional-deps, PR gate, and prepare verified")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="EraLLM lockstep version and changeset manager")
    sub = p.add_subparsers(dest="cmd", required=True)

    def _sp(name: str, help_s: str, fn: object, *, repo: str = "") -> argparse.ArgumentParser:
        sp = sub.add_parser(name, help=help_s)
        if repo == "pos":
            sp.add_argument("repo", nargs="?", default=".")
        elif repo == "opt":
            sp.add_argument("--repo", default=".")
        sp.set_defaults(func=fn)
        return sp

    _sp(
        "check", "Verify lockstep version anchors and changesets", cmd_check, repo="pos"
    ).add_argument("--expect-tag", default=None)
    _sp("status", "Show pending changesets and next SemVer", cmd_status, repo="pos").add_argument(
        "--json", action="store_true"
    )
    p_pr = _sp("check-pr", "Check whether a PR requires a changeset", cmd_check_pr, repo="opt")
    for opt in ("--base", "--head", "--labels", "--author"):
        p_pr.add_argument(opt, default="")
    p_pr.add_argument("--changed-file", dest="changed_files", action="append", default=[])

    p_new = _sp("new", "Create a new .changesets/<slug>.md file", cmd_new, repo="opt")
    p_new.add_argument("--bump", choices=BUMP_LEVELS, required=True)
    p_new.add_argument("--category", choices=CATEGORIES, required=True)
    for opt in ("--slug", "--summary"):
        p_new.add_argument(opt, required=True)
    p_new.add_argument("--scope", action="append", default=[])
    for flag in ("--breaking", "--force"):
        p_new.add_argument(flag, action="store_true")

    p_prep = _sp(
        "prepare", "Atomically bump lockstep versions and CHANGELOG.md", cmd_prepare, repo="opt"
    )
    for opt in ("--version", "--date"):
        p_prep.add_argument(opt, default="")
    for flag in ("--dry-run", "--no-lock"):
        p_prep.add_argument(flag, action="store_true")

    _sp("self-test", "Run synthetic verification suite", cmd_self_test)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
