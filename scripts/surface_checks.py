#!/usr/bin/env python3
"""Cross-language public surface & CLI command contract checks (Python 3.11+ stdlib).

Subcommands:
  commands [--check | --write] [repo]   Extract fenced shell CLI commands into/against
                                        `docs/contract/commands.lock` (sorted, line-number-free).
  site-commands <dist_dir> [--lock P]   Verify every `erallm` command inside rendered website
                                        HTML `<pre>` tags exists in `commands.lock`.
  terms [repo]                          Check public surface files for leaked internal codenames
                                        and bare `spec` (AGENTS.md Rule 6).
  self-test                             Prove every check catches synthetic drift/violations.
"""

from __future__ import annotations

import argparse
import datetime as dt
import difflib
import json
import re
import shlex
import sys
import tomllib
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from _surface_selftest import run_self_test
from commit_check import PUBLIC_CODENAME_RE

LOCK_REL = "docs/contract/commands.lock"
METRICS_REL = "eval/published/metrics.json"
WEBSITE_TS_REL = "website/src/data/metrics.ts"
EXPECTED_SITE_SECTIONS = ("results", "hardware", "install", "roadmap", "faq", "cite")
EXPECTED_SITE_FIGS = ("fig/pareto-frontier-1600.webp", "fig/speed-and-hardware-1600.webp")
SHELL_LANGS = frozenset({"bash", "sh", "shell", "console"})
REGISTERED_BINARIES = frozenset({"erallm"})
KNOWN_BINARIES = frozenset({"erallm", "erallm-format", "erallm-quant", "erallm-eval"})
SHELL_SPLIT_TOKENS = frozenset({"&&", "||", ";", "|", "&", "\n"})
ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=.*$")

FENCE_OPEN_RE = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")
PUB_CODENAME_RE = PUBLIC_CODENAME_RE
VOID_TAGS = frozenset(
    {
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "param",
        "source",
        "track",
        "wbr",
    }
)
BARE_SPEC_RE = re.compile(r"(?<![A-Za-z0-9_/`-])spec(?![A-Za-z0-9_/`-])", re.IGNORECASE)
URL_RE = re.compile(r"https?://\S+")
INLINE_CODE_RE = re.compile(r"`[^`\n]+`")


def command_doc_files(root: Path) -> list[Path]:
    candidates: list[Path] = [
        root / "README.md",
        root / "docs/quickstart.md",
        root / "CHANGELOG.md",
        root / "format/python/README.md",
        root / "quant/README.md",
        root / "eval/README.md",
        root / "python/erallm/README.md",
        root / "website/public/llms.txt",
    ]
    candidates.extend(sorted((root / "docs/hf_model_cards").glob("*.md")))
    if (root / ".changesets").is_dir():
        candidates.extend(
            p for p in sorted((root / ".changesets").glob("*.md")) if p.name != "README.md"
        )
    return [p for p in candidates if p.is_file()]


def public_surface_files(root: Path) -> list[Path]:
    candidates: list[Path] = [
        root / "README.md",
        root / "ROADMAP.md",
        root / "docs/quickstart.md",
        root / "CHANGELOG.md",
        root / "website/public/llms.txt",
        root / "website/src/data/metrics.ts",
        root / "eval/published/metrics.json",
        root / "quant/src/erallm_quant/presets/public_presets.json",
        root / "python/erallm/README.md",
    ]
    candidates.extend(sorted((root / "docs/hf_model_cards").glob("*.md")))
    candidates.extend(sorted((root / "runtime/crates/erallm/tests").glob("*.txt")))
    if (root / ".changesets").is_dir():
        candidates.extend(
            p for p in sorted((root / ".changesets").glob("*.md")) if p.name != "README.md"
        )
    return [p for p in candidates if p.is_file()]


def extract_shell_fences(markdown: str) -> list[tuple[str, str]]:
    """Return list of (status, block_text) for bash/sh/shell/console fenced blocks."""
    out: list[tuple[str, str]] = []
    lines = markdown.splitlines()
    i = 0
    while i < len(lines):
        m = FENCE_OPEN_RE.match(lines[i])
        if not m:
            i += 1
            continue
        fence_seq = m.group(1)
        info = m.group(2).strip().split()
        lang = info[0].lower() if info else ""
        is_planned = "planned" in {t.lower() for t in info[1:]}
        buf: list[str] = []
        i += 1
        close_re = re.compile(rf"^\s*{re.escape(fence_seq[0])}{{{len(fence_seq)},}}\s*$")
        while i < len(lines) and not close_re.match(lines[i]):
            buf.append(lines[i])
            i += 1
        i += 1
        if lang in SHELL_LANGS:
            out.append(("planned" if is_planned else "ok", "\n".join(buf)))
    return out


def normalize_binary(tok: str) -> str:
    for prefix in ("./target/release/", "./target/debug/", "./"):
        if tok.startswith(prefix):
            tok = tok[len(prefix) :]
    return tok


def parse_shell_commands(block: str) -> list[tuple[str, list[str]]]:
    """Tokenize a shell snippet into (binary, argv_after_binary) for known EraLLM CLIs."""
    # Join backslash-newline continuations before splitting lines.
    joined = re.sub(r"\\\r?\n", " ", block)
    results: list[tuple[str, list[str]]] = []
    for raw_line in joined.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("$ "):
            line = line[2:].strip()
        lex = shlex.shlex(line, posix=True, punctuation_chars=True)
        lex.whitespace_split = True
        lex.commenters = "#"
        try:
            tokens = list(lex)
        except ValueError:
            continue
        segments: list[list[str]] = []
        cur: list[str] = []
        for tok in tokens:
            if tok in SHELL_SPLIT_TOKENS:
                if cur:
                    segments.append(cur)
                    cur = []
            else:
                cur.append(tok)
        if cur:
            segments.append(cur)
        for seg in segments:
            while seg and ENV_ASSIGN_RE.match(seg[0]):
                seg.pop(0)
            if not seg:
                continue
            binary = normalize_binary(seg[0])
            if binary in KNOWN_BINARIES:
                results.append((binary, seg[1:]))
    return results


def collect_doc_commands(root: Path) -> tuple[list[tuple[str, str, list[str]]], list[str]]:
    entries: dict[tuple[str, str, str], tuple[str, str, list[str]]] = {}
    errors: list[str] = []
    for path in command_doc_files(root):
        rel = str(path.relative_to(root))
        for status, block in extract_shell_fences(path.read_text(encoding="utf-8")):
            for binary, argv in parse_shell_commands(block):
                if binary not in REGISTERED_BINARIES:
                    errors.append(
                        f"{rel}: unregistered binary `{binary}` in shell fence "
                        "(add a real parser judge before documenting fenced invocations)"
                    )
                    continue
                argv_json = json.dumps(argv, ensure_ascii=False)
                key = (status, binary, argv_json)
                entries[key] = (status, binary, argv)
    ordered = sorted(entries.values(), key=lambda x: (x[0], x[1], json.dumps(x[2])))
    return ordered, errors


def render_lock(entries: list[tuple[str, str, list[str]]]) -> str:
    header = [
        "# Generated by `python3 scripts/surface_checks.py commands --write`. Do not hand-edit.",
        "# Format: <status>\\t<binary>\\t<argv JSON>",
    ]
    rows = [
        f"{status}\t{binary}\t{json.dumps(argv, ensure_ascii=False)}"
        for status, binary, argv in entries
    ]
    return "\n".join(header + rows) + "\n"


def parse_lock(text: str) -> dict[tuple[str, str], set[str]]:
    """Return mapping (binary, argv_json) -> set of allowed statuses (`ok`, `planned`)."""
    out: dict[tuple[str, str], set[str]] = {}
    for ln in text.splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split("\t")
        if len(parts) != 3:
            raise ValueError(f"malformed commands.lock row: `{ln}`")
        status, binary, argv_json = parts
        if status not in ("ok", "planned"):
            raise ValueError(f"invalid status `{status}` in commands.lock")
        json.loads(argv_json)
        out.setdefault((binary, argv_json), set()).add(status)
    return out


class _PreExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: list[tuple[bool, str]] = []
        self._planned_stack: list[bool] = []
        self._in_pre = False
        self._pre_planned = False
        self._buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag_l = tag.lower()
        if tag_l in VOID_TAGS:
            return
        attr_names = {k.lower() for k, _ in attrs}
        inherited = self._planned_stack[-1] if self._planned_stack else False
        is_planned = inherited or ("data-planned" in attr_names)
        self._planned_stack.append(is_planned)
        if tag_l == "pre":
            self._in_pre = True
            self._pre_planned = is_planned
            self._buf = []

    def handle_endtag(self, tag: str) -> None:
        tag_l = tag.lower()
        if tag_l in VOID_TAGS:
            return
        if tag_l == "pre" and self._in_pre:
            self.blocks.append((self._pre_planned, "".join(self._buf)))
            self._in_pre = False
            self._buf = []
        if self._planned_stack:
            self._planned_stack.pop()

    def handle_data(self, data: str) -> None:
        if self._in_pre:
            self._buf.append(data)


def check_site_commands(dist_dir: Path, lock_path: Path) -> tuple[int, list[str]]:
    lock_map = parse_lock(lock_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    checked = 0
    for html_path in sorted(dist_dir.rglob("*.html")):
        parser = _PreExtractor()
        parser.feed(html_path.read_text(encoding="utf-8", errors="ignore"))
        rel = str(html_path.relative_to(dist_dir))
        for is_planned, text in parser.blocks:
            for binary, argv in parse_shell_commands(text):
                checked += 1
                argv_json = json.dumps(argv, ensure_ascii=False)
                statuses = lock_map.get((binary, argv_json), set())
                if is_planned:
                    if not (statuses & {"planned", "ok"}):
                        errors.append(
                            f"{rel}: planned `<pre>` command `{binary} {argv_json}` not in {lock_path.name}"
                        )
                elif "ok" not in statuses:
                    errors.append(
                        f"{rel}: `<pre>` command `{binary} {argv_json}` is not verified `ok` in {lock_path.name}"
                    )
    if checked == 0:
        errors.append(
            f"{dist_dir}: extracted 0 EraLLM CLI commands from rendered HTML (refusing vacuous pass)"
        )
    return checked, errors


class _SiteContentParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.titles: list[str] = []
        self.meta_desc: str = ""
        self.canonical: str = ""
        self.h1_count: int = 0
        self.section_ids: set[str] = set()
        self.hrefs: set[str] = set()
        self.json_lds: list[str] = []
        self._in_title = False
        self._in_json_ld = False
        self._buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag_l = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        if tag_l == "title":
            self._in_title = True
            self._buf = []
        elif tag_l == "meta" and attr_map.get("name", "").lower() == "description":
            self.meta_desc = attr_map.get("content", "").strip()
        elif tag_l == "link" and attr_map.get("rel", "").lower() == "canonical":
            self.canonical = attr_map.get("href", "").strip()
        elif tag_l == "a" and (href := attr_map.get("href", "").strip()):
            self.hrefs.add(href)
        elif tag_l == "h1":
            self.h1_count += 1
        elif tag_l == "section" and (sec_id := attr_map.get("id", "").strip()):
            self.section_ids.add(sec_id)
        elif tag_l == "script" and attr_map.get("type", "").lower() == "application/ld+json":
            self._in_json_ld = True
            self._buf = []

    def handle_endtag(self, tag: str) -> None:
        tag_l = tag.lower()
        if tag_l == "title" and self._in_title:
            self.titles.append("".join(self._buf).strip())
            self._in_title = False
            self._buf = []
        elif tag_l == "script" and self._in_json_ld:
            self.json_lds.append("".join(self._buf).strip())
            self._in_json_ld = False
            self._buf = []

    def handle_data(self, data: str) -> None:
        if self._in_title or self._in_json_ld:
            self._buf.append(data)


_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_METRICS_DATE_TS_RE = re.compile(r'export\s+const\s+METRICS_DATE\s*=\s*"([^"]+)"')
_PAGE_DATE_TS_RE = re.compile(r'export\s+const\s+PAGE_DATE\s*=\s*"([^"]+)"')


def _is_valid_iso_date(val: Any) -> bool:
    if not isinstance(val, str) or not _ISO_DATE_RE.fullmatch(val):
        return False
    try:
        dt.date.fromisoformat(val)
        return True
    except ValueError:
        return False


def _has_exact_ver_tok(text: str, tok: str) -> bool:
    left = "" if tok.startswith("/") else r"(?<![0-9A-Za-z._-])"
    return re.search(rf"{left}{re.escape(tok)}(?![0-9A-Za-z_-]|\.\d)", text) is not None


def check_site_content(dist_dir: Path, root: Path) -> list[str]:
    """Verify built website HTML metadata, sections, version, checkpoints, links, and assets."""
    errors: list[str] = []
    index_html = dist_dir / "index.html"
    not_found_html = dist_dir / "404.html"
    for p, name in ((index_html, "index.html"), (not_found_html, "404.html")):
        if not p.is_file() or p.stat().st_size == 0:
            errors.append(f"{dist_dir}: missing or empty `{name}`")
    cargo_p = root / "Cargo.toml"
    metrics_p = root / METRICS_REL
    ts_p = root / WEBSITE_TS_REL
    if not cargo_p.is_file():
        errors.append(f"missing `{cargo_p}`")
        return errors
    if not metrics_p.is_file():
        errors.append(f"missing `{metrics_p}`")
        return errors
    if not ts_p.is_file():
        errors.append(f"missing `{ts_p}`")
        return errors
    ver = str(tomllib.loads(cargo_p.read_text("utf-8"))["workspace"]["package"]["version"])
    tag = f"v{ver}"
    release_href = f"https://github.com/erallm/erallm/releases/tag/{tag}"
    metrics: dict[str, Any] = json.loads(metrics_p.read_text("utf-8"))
    exported = [
        c for c in metrics.get("checkpoints", []) if c.get("status", "exported") == "exported"
    ]
    if not exported:
        errors.append(f"{METRICS_REL}: no exported checkpoints declared")
    metrics_date = metrics.get("metrics_date")
    if not _is_valid_iso_date(metrics_date):
        errors.append(f"{METRICS_REL}: missing or invalid `metrics_date`")
        metrics_date = ""
    ts_txt = ts_p.read_text(encoding="utf-8", errors="ignore")
    m_md = _METRICS_DATE_TS_RE.search(ts_txt)
    ts_metrics_date = m_md.group(1) if m_md else ""
    if not _is_valid_iso_date(ts_metrics_date):
        errors.append(f"{WEBSITE_TS_REL}: missing or invalid `METRICS_DATE`")
    elif metrics_date and ts_metrics_date != metrics_date:
        errors.append(
            f"{WEBSITE_TS_REL}: METRICS_DATE `{ts_metrics_date}` != {METRICS_REL} `{metrics_date}`"
        )
    m_pd = _PAGE_DATE_TS_RE.search(ts_txt)
    page_date = m_pd.group(1) if m_pd else ""
    if not _is_valid_iso_date(page_date):
        errors.append(f"{WEBSITE_TS_REL}: missing or invalid `PAGE_DATE`")
        page_date = ""
    expected_collection = _expected_collection_url(root)

    if index_html.is_file() and index_html.stat().st_size > 0:
        raw = index_html.read_text(encoding="utf-8", errors="ignore")
        parser = _SiteContentParser()
        parser.feed(raw)
        if not any(t for t in parser.titles):
            errors.append("index.html: missing non-empty `<title>`")
        if not parser.meta_desc:
            errors.append('index.html: missing non-empty `<meta name="description">`')
        if not parser.canonical:
            errors.append('index.html: missing `<link rel="canonical">`')
        if parser.h1_count != 1:
            errors.append(f"index.html: expected exactly 1 `<h1>`, found {parser.h1_count}")
        for sec in EXPECTED_SITE_SECTIONS:
            if sec not in parser.section_ids:
                errors.append(f'index.html: missing expected `<section id="{sec}">`')
        if not parser.json_lds:
            errors.append('index.html: missing `<script type="application/ld+json">`')
        else:
            for idx, blob in enumerate(parser.json_lds, 1):
                try:
                    json.loads(blob)
                except json.JSONDecodeError as exc:
                    errors.append(f"index.html: invalid JSON-LD block #{idx}: {exc}")
        if not _has_exact_ver_tok(raw, tag):
            errors.append(f"index.html: missing expected version token `{tag}`")
        if release_href not in parser.hrefs:
            errors.append(f'index.html: missing rendered release link `<a href="{release_href}">`')
        if not any(h.startswith(expected_collection) for h in parser.hrefs):
            errors.append(
                f'index.html: missing rendered HF Collection link `<a href="{expected_collection}">`'
            )
        for label, d_tok in (("METRICS_DATE", metrics_date), ("PAGE_DATE", page_date)):
            if d_tok and d_tok not in raw:
                errors.append(f"index.html: missing expected {label} `{d_tok}`")
        for c in exported:
            hf_url = f"https://huggingface.co/{c['repo']}"
            if hf_url not in parser.hrefs:
                errors.append(
                    f'index.html: missing rendered HF checkpoint link `<a href="{hf_url}">`'
                )
            for tok in (c["variant"], c["manifest_prefix"]):
                if tok not in raw:
                    errors.append(f"index.html: missing exported checkpoint token `{tok}`")

    llms_p = dist_dir / "llms.txt"
    if not llms_p.is_file():
        errors.append(f"{dist_dir}: missing `llms.txt`")
    else:
        llms_txt = llms_p.read_text(encoding="utf-8", errors="ignore")
        for tok in (tag, f"/releases/tag/{tag}"):
            if not _has_exact_ver_tok(llms_txt, tok):
                errors.append(f"dist/llms.txt: missing expected token `{tok}`")

    sitemap_p = dist_dir / "sitemap.xml"
    if not sitemap_p.is_file():
        errors.append(f"{dist_dir}: missing `sitemap.xml`")
    elif "https://erallm.dev/" not in sitemap_p.read_text(encoding="utf-8", errors="ignore"):
        errors.append("dist/sitemap.xml: missing `https://erallm.dev/`")

    for fig in EXPECTED_SITE_FIGS:
        fp = dist_dir / fig
        if not fp.is_file() or fp.stat().st_size == 0:
            errors.append(f"{dist_dir}: missing or empty `{fig}`")
    return errors


_HF_COLLECTION_PREFIX = "https://huggingface.co/collections/erallm-dev/"
_HF_COLLECTION_TS_RE = re.compile(r'export\s+const\s+HF_COLLECTION\s*=\s*"([^"]+)"')
_HF_MODEL_PREFIX = "https://huggingface.co/erallm-dev/"
_FRONT_MATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*(?:\n|\Z)", re.DOTALL)


def _expected_collection_url(root: Path) -> str:
    ts_p = root / WEBSITE_TS_REL
    if ts_p.is_file():
        m = _HF_COLLECTION_TS_RE.search(ts_p.read_text(encoding="utf-8", errors="ignore"))
        if m:
            return m.group(1)
    return _HF_COLLECTION_PREFIX


def check_model_cards(root: Path) -> list[str]:
    """Verify exact bidirectional HF Model Card set against metrics.json + ADR-0004 metadata."""
    metrics_p = root / METRICS_REL
    if not metrics_p.is_file():
        return [f"missing canonical metrics file `{METRICS_REL}` for Model Card verification"]
    metrics: dict[str, Any] = json.loads(metrics_p.read_text(encoding="utf-8"))
    exported = [
        c for c in metrics.get("checkpoints", []) if c.get("status", "exported") == "exported"
    ]
    if not exported:
        return [f"{METRICS_REL}: no exported checkpoints declared"]
    cards_dir = root / "docs/hf_model_cards"
    if not cards_dir.is_dir():
        return ["missing `docs/hf_model_cards` directory"]

    expected_by_stem: dict[str, dict[str, Any]] = {}
    for c in exported:
        repo = str(c.get("repo", ""))
        stem = repo.split("/")[-1]
        expected_by_stem[stem] = c

    actual_paths = sorted(cards_dir.glob("*.md"))
    actual_by_stem = {p.stem: p for p in actual_paths}
    errors: list[str] = []
    for missing_s in sorted(set(expected_by_stem) - set(actual_by_stem)):
        errors.append(f"docs/hf_model_cards: missing expected Model Card `{missing_s}.md`")
    for extra_s in sorted(set(actual_by_stem) - set(expected_by_stem)):
        errors.append(
            f"docs/hf_model_cards: unexpected extra Model Card `{extra_s}.md` not in {METRICS_REL}"
        )

    expected_collection = _expected_collection_url(root)
    for stem, ckpt in sorted(expected_by_stem.items()):
        path = actual_by_stem.get(stem)
        if path is None:
            continue
        rel = str(path.relative_to(root))
        txt = path.read_text(encoding="utf-8", errors="ignore")
        m_fm = _FRONT_MATTER_RE.match(txt)
        if m_fm is None or not re.search(r"(?m)^library_name:\s*erallm\s*$", m_fm.group(1)):
            errors.append(f"{rel}: missing `library_name: erallm` in YAML front matter (ADR-0004)")
        if expected_collection not in txt:
            errors.append(
                f"{rel}: missing HuggingFace Collection link `{expected_collection}` (ADR-0004)"
            )
        if (pfx := str(ckpt.get("manifest_prefix", ""))) and pfx not in txt:
            errors.append(f"{rel}: missing own manifest prefix `{pfx}` from {METRICS_REL}")
        for sib_stem, sib_ckpt in sorted(expected_by_stem.items()):
            if sib_stem == stem:
                continue
            sib_url = f"https://huggingface.co/{sib_ckpt['repo']}"
            if sib_url not in txt:
                errors.append(f"{rel}: missing sibling Model Card link `{sib_url}` (ADR-0004)")
    return errors


def check_terms(root: Path) -> tuple[int, list[str]]:
    errors: list[str] = []
    files = public_surface_files(root)
    for path in files:
        rel = str(path.relative_to(root))
        txt = path.read_text(encoding="utf-8", errors="ignore")
        m_code = PUB_CODENAME_RE.search(txt)
        if m_code:
            errors.append(f"{rel}: internal codename leaked on public surface `{m_code.group(0)}`")
        if path.suffix == ".md":
            # Check prose outside fenced code blocks, inline code, and URLs for bare `spec`.
            in_fence = False
            for lineno, line in enumerate(txt.splitlines(), 1):
                if FENCE_OPEN_RE.match(line):
                    in_fence = not in_fence
                    continue
                if in_fence:
                    continue
                prose = INLINE_CODE_RE.sub("", URL_RE.sub("", line))
                m_spec = BARE_SPEC_RE.search(prose)
                if m_spec:
                    errors.append(
                        f"{rel}:{lineno}: bare `{m_spec.group(0)}` forbidden on public docs (AGENTS.md Rule 6)"
                    )
    errors.extend(check_model_cards(root))
    return len(files), errors


def cmd_commands(args: argparse.Namespace) -> int:
    root = Path(args.repo).resolve()
    entries, errors = collect_doc_commands(root)
    if not entries:
        errors.append(
            f"{root}: extracted 0 EraLLM CLI commands from public docs (refusing empty lock)"
        )
    if errors:
        for e in errors:
            print(f"  FAIL: {e}", file=sys.stderr)
        return 1
    rendered = render_lock(entries)
    lock_path = root / LOCK_REL
    if args.write:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        lock_path.write_text(rendered, encoding="utf-8")
        print(f"[surface-commands] wrote {LOCK_REL} ({len(entries)} command(s))")
        return 0
    if not lock_path.is_file():
        print(
            f"  FAIL: missing {LOCK_REL}; run `python3 scripts/surface_checks.py commands --write`",
            file=sys.stderr,
        )
        return 1
    current = lock_path.read_text(encoding="utf-8")
    if current != rendered:
        diff = "".join(
            difflib.unified_diff(
                current.splitlines(keepends=True),
                rendered.splitlines(keepends=True),
                fromfile=LOCK_REL,
                tofile="extracted",
            )
        )
        print(diff, file=sys.stderr)
        print(
            "[surface-commands] FAIL: commands.lock drifted; "
            "run `python3 scripts/surface_checks.py commands --write`",
            file=sys.stderr,
        )
        return 1
    print(f"[surface-commands] ok: {len(entries)} command(s) match {LOCK_REL}")
    return 0


def cmd_site_commands(args: argparse.Namespace) -> int:
    dist_dir = Path(args.dist_dir).resolve()
    lock_path = Path(args.lock).resolve()
    if not dist_dir.is_dir():
        print(f"  FAIL: dist dir not found: {dist_dir}", file=sys.stderr)
        return 1
    if not lock_path.is_file():
        print(f"  FAIL: lock file not found: {lock_path}", file=sys.stderr)
        return 1
    checked, errors = check_site_commands(dist_dir, lock_path)
    for e in errors:
        print(f"  FAIL: {e}", file=sys.stderr)
    if errors:
        print(f"[site-commands] FAIL: {len(errors)} violation(s)", file=sys.stderr)
        return 1
    print(
        f"[site-commands] ok: {checked} rendered HTML command(s) verified against {lock_path.name}"
    )
    return 0


def cmd_site_content(args: argparse.Namespace) -> int:
    dist_dir = Path(args.dist_dir).resolve()
    root = Path(args.repo).resolve()
    if not dist_dir.is_dir():
        print(f"  FAIL: dist dir not found: {dist_dir}", file=sys.stderr)
        return 1
    errors = check_site_content(dist_dir, root)
    for e in errors:
        print(f"  FAIL: {e}", file=sys.stderr)
    if errors:
        print(f"[site-content] FAIL: {len(errors)} violation(s)", file=sys.stderr)
        return 1
    print(
        f"[site-content] ok: rendered site in {dist_dir.name} matches repo version and checkpoints"
    )
    return 0


def cmd_terms(args: argparse.Namespace) -> int:
    root = Path(args.repo).resolve()
    n_files, errors = check_terms(root)
    for e in errors:
        print(f"  FAIL: {e}", file=sys.stderr)
    if errors:
        print(f"[surface-terms] FAIL: {len(errors)} violation(s)", file=sys.stderr)
        return 1
    print(f"[surface-terms] ok: {n_files} public surface file(s) clean")
    return 0


def cmd_self_test(_: argparse.Namespace) -> int:
    return run_self_test(sys.modules[__name__])


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="EraLLM cross-language public surface contract checks")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_cmd = sub.add_parser("commands", help="Extract or check docs/contract/commands.lock")
    mode = p_cmd.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", default=True)
    mode.add_argument("--write", action="store_true")
    p_cmd.add_argument("repo", nargs="?", default=".")
    p_cmd.set_defaults(func=cmd_commands)

    p_site = sub.add_parser("site-commands", help="Verify HTML <pre> commands against lock")
    p_site.add_argument("dist_dir", nargs="?", default="website/dist/client")
    p_site.add_argument("--lock", default=LOCK_REL)
    p_site.set_defaults(func=cmd_site_commands)

    p_sc = sub.add_parser(
        "site-content", help="Verify rendered website HTML metadata, version, sections, and assets"
    )
    p_sc.add_argument("dist_dir", nargs="?", default="website/dist/client")
    p_sc.add_argument("--repo", default=".")
    p_sc.set_defaults(func=cmd_site_content)

    p_terms = sub.add_parser("terms", help="Verify public surface terminology and codename hygiene")
    p_terms.add_argument("repo", nargs="?", default=".")
    p_terms.set_defaults(func=cmd_terms)

    p_st = sub.add_parser("self-test", help="Run synthetic self-test suite")
    p_st.set_defaults(func=cmd_self_test)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
