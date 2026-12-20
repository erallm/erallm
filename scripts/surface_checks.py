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
import difflib
import json
import re
import shlex
import sys
import tempfile
from html.parser import HTMLParser
from pathlib import Path

from commit_check import PUBLIC_CODENAME_RE

LOCK_REL = "docs/contract/commands.lock"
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
    return checked, errors


_HF_COLLECTION_PREFIX = "https://huggingface.co/collections/erallm-dev/"
_HF_MODEL_PREFIX = "https://huggingface.co/erallm-dev/"
_FRONT_MATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*(?:\n|\Z)", re.DOTALL)


def check_model_cards(root: Path) -> list[str]:
    """Verify ADR-0004 Model Card front matter (`library_name: erallm`), Collection, and sibling links."""
    cards_dir = root / "docs/hf_model_cards"
    if not cards_dir.is_dir():
        return []
    cards = sorted(cards_dir.glob("*.md"))
    if not cards:
        return []
    errors: list[str] = []
    for path in cards:
        rel = str(path.relative_to(root))
        txt = path.read_text(encoding="utf-8", errors="ignore")
        m_fm = _FRONT_MATTER_RE.match(txt)
        if m_fm is None or not re.search(r"(?m)^library_name:\s*erallm\s*$", m_fm.group(1)):
            errors.append(f"{rel}: missing `library_name: erallm` in YAML front matter (ADR-0004)")
        if _HF_COLLECTION_PREFIX not in txt:
            errors.append(
                f"{rel}: missing HuggingFace Collection link `{_HF_COLLECTION_PREFIX}...` (ADR-0004)"
            )
        for sibling in cards:
            if sibling == path:
                continue
            sib_url = f"{_HF_MODEL_PREFIX}{sibling.stem}"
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
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "docs/contract").mkdir(parents=True)
        (root / "dist").mkdir(parents=True)
        (root / "README.md").write_text(
            "# Demo\n\n```bash\n./target/release/erallm --version\n```\n\n"
            "```bash planned\nerallm run erallm-dev/demo\n```\n",
            encoding="utf-8",
        )
        assert main(["commands", "--write", str(root)]) == 0
        assert main(["commands", "--check", str(root)]) == 0

        # Drift must fail
        (root / "README.md").write_text(
            "# Demo\n\n```bash\nerallm check --json\n```\n", encoding="utf-8"
        )
        assert main(["commands", "--check", str(root)]) == 1

        # Site HTML checks: verified ok passes, unverified HF ref fails, data-planned passes
        lock = root / LOCK_REL
        (root / "dist/index.html").write_text(
            "<pre><code>erallm --version</code></pre>"
            "<pre data-planned><code>erallm run erallm-dev/demo</code></pre>",
            encoding="utf-8",
        )
        assert main(["site-commands", str(root / "dist"), "--lock", str(lock)]) == 0

        (root / "dist/index.html").write_text(
            "<pre><code>erallm run erallm-dev/demo</code></pre>", encoding="utf-8"
        )
        assert main(["site-commands", str(root / "dist"), "--lock", str(lock)]) == 1

        # Void tags (<br> and <br/>) inside data-planned must not leak planned=True or pop parent
        for void_tag in ("<br>", "<br/>"):
            (root / "dist/index.html").write_text(
                f"<div data-planned>{void_tag}<pre><code>erallm run erallm-dev/demo</code></pre></div>"
                "<pre><code>erallm run erallm-dev/demo</code></pre>",
                encoding="utf-8",
            )
            assert main(["site-commands", str(root / "dist"), "--lock", str(lock)]) == 1

        # Terms check catches bare spec and codenames
        (root / "README.md").write_text("Clean Checkpoint doc.\n", encoding="utf-8")
        assert main(["terms", str(root)]) == 0
        (root / "README.md").write_text("Check this bare spec here.\n", encoding="utf-8")
        assert main(["terms", str(root)]) == 1
        (root / "README.md").write_text("Leak " + "ev" + "orun name.\n", encoding="utf-8")
        assert main(["terms", str(root)]) == 1
        (root / "README.md").write_text("Clean Checkpoint doc.\n", encoding="utf-8")

        # Model Card metadata & sibling-link gate (F13)
        cards = root / "docs/hf_model_cards"
        cards.mkdir(parents=True)
        card_a = cards / "Demo-EraLLM-3.3bpw.md"
        card_b = cards / "Demo-EraLLM-4.2bpw.md"
        ok_a = (
            "---\nlibrary_name: erallm\n---\n"
            "https://huggingface.co/collections/erallm-dev/demo\n"
            "https://huggingface.co/erallm-dev/Demo-EraLLM-4.2bpw\n"
        )
        ok_b = (
            "---\nlibrary_name: erallm\n---\n"
            "https://huggingface.co/collections/erallm-dev/demo\n"
            "https://huggingface.co/erallm-dev/Demo-EraLLM-3.3bpw\n"
        )
        card_a.write_text(ok_a, encoding="utf-8")
        card_b.write_text(ok_b, encoding="utf-8")
        assert main(["terms", str(root)]) == 0
        for broken in (
            ok_b.replace("library_name: erallm\n", ""),
            ok_b.replace("https://huggingface.co/collections/erallm-dev/demo", "removed"),
            ok_b.replace("https://huggingface.co/erallm-dev/Demo-EraLLM-3.3bpw", "removed"),
        ):
            card_b.write_text(broken, encoding="utf-8")
            assert main(["terms", str(root)]) == 1

    print(
        "[surface-self-test] ok: commands lock, site-commands, terms, and model-card checks verified"
    )
    return 0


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
    p_site.add_argument("dist_dir")
    p_site.add_argument("--lock", default=LOCK_REL)
    p_site.set_defaults(func=cmd_site_commands)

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
