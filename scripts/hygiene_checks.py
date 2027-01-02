#!/usr/bin/env python3
"""EraLLM monorepo hygiene checks (0-GPU, Python 3.11+ stdlib only).

Invoked by `scripts/check.sh`. Subcommands:
  config         parse-validate TOML/YAML, governance files, SHA-pinned actions, runner allowlist.
  dag            verify Rust workspace 4-layer DAG via manifests, cargo metadata, and ARCHITECTURE.md.
  forbid-unsafe  verify `#![forbid(unsafe_code)]` on all safe Rust crates.
  no-python      verify zero Python/PyTorch/Triton code under `runtime/` (with min-file floor).
  py-imports     AST-check bounded-context Python import direction (`format` leaf, no cross-leaks).
  filesize       enforce <= 800 line hard cap across `.rs/.py/.cu/.cuh/.cpp/.h` (0 allowlist).
  privacy        structural privacy guard, zero-`/tmp`, and zero-GPU-in-CI checks.
  self-test      prove dag, filesize, py-imports, and privacy reject synthetic violations.
"""

from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

from commit_check import PUBLIC_CODENAME_RE, STRUCTURAL_PRIVACY_PATTERNS

HARD_MAX_LINES = 800
SOURCE_EXTS = (".rs", ".py", ".cu", ".cuh", ".cpp", ".h")
DEP_SECTIONS = ("dependencies", "build-dependencies", "dev-dependencies")
HOSTED_RUNNERS = frozenset(
    {"ubuntu-latest", "ubuntu-24.04", "ubuntu-24.04-arm", "macos-15", "windows-2022"}
)
EXTRA_WRITE_ALLOWLIST = frozenset(
    {
        ("actions", "write", ".github/workflows/rerun-unacquired.yml:rerun"),
        ("pull-requests", "write", ".github/workflows/labeler.yml:label"),
    }
)
RELEASE_WORKFLOWS_WRITE_ALLOWLIST = frozenset(
    {f".github/workflows/release-{k}.yml" for k in ("rust", "python", "binaries", "containers")}
)
WEBSITE_GENERATED_SUBDIRS = frozenset({"node_modules", ".void", "dist", ".cloudflare"})
SHA40_RE = re.compile(r"^[0-9a-f]{40}$")

REQUIRED_ROOT_FILES = (
    "README.md",
    "LICENSE",
    "THIRD_PARTY_NOTICES.md",
    "CITATION.cff",
    "AGENTS.md",
    "GLOSSARY-MAP.md",
    "Cargo.toml",
    "Cargo.lock",
    "rust-toolchain.toml",
    "rustfmt.toml",
    "clippy.toml",
    "deny.toml",
    "pyproject.toml",
    "uv.lock",
    ".clang-format",
    ".pre-commit-config.yaml",
    "docs/ARCHITECTURE.md",
    "format/GLOSSARY.md",
    "format/FORMAT.md",
    "format/codecs/trellis-w15/CODEC.md",
    "format/codecs/trellis-w15/table.json",
    "format/vectors/MANIFEST.json",
    "quant/GLOSSARY.md",
    "runtime/GLOSSARY.md",
    "eval/GLOSSARY.md",
    ".github/workflows/ci.yml",
    "scripts/check.sh",
    "scripts/gen_format.py",
    "scripts/crate_layers.tsv",
    "scripts/file_size_budget.tsv",
)

FORBID_UNSAFE_ROOTS = (
    "format/rust/src/lib.rs",
    "runtime/crates/erallm-runtime/src/lib.rs",
    "runtime/crates/erallm-tokenizer/src/lib.rs",
    "runtime/crates/erallm-server/src/lib.rs",
    "runtime/crates/erallm/src/main.rs",
)


class Report:
    def __init__(self, name: str) -> None:
        self.name = name
        self.errors: list[str] = []
        self.summary = ""

    def fail(self, msg: str) -> None:
        self.errors.append(msg)

    def finish(self, summary: str) -> int:
        for e in self.errors:
            print(f"  FAIL: {e}")
        status = "FAIL" if self.errors else "ok"
        print(f"[{self.name}] {status}: {summary} ({len(self.errors)} violation(s))")
        return 1 if self.errors else 0


def load_yaml(path: Path) -> object:
    try:
        import yaml  # type: ignore[import-not-found]

        with path.open("rb") as fh:
            return yaml.safe_load(fh)
    except ImportError:
        pass
    ruby = shutil.which("ruby")
    if ruby is None:
        raise RuntimeError("no YAML parser available (install PyYAML or provide `ruby`)")
    prog = (
        "require 'yaml'; require 'json'; "
        "puts JSON.generate(YAML.safe_load(File.read(ARGV[0]), aliases: true))"
    )
    out = subprocess.run([ruby, "-e", prog, str(path)], capture_output=True, text=True, check=False)
    if out.returncode != 0:
        raise ValueError(out.stderr.strip() or "ruby YAML parse failed")
    return json.loads(out.stdout)


def check_permissions(rep: Report, where: str, perms: object, allow_release: bool) -> None:
    if perms is None:
        return
    if not isinstance(perms, dict):
        rep.fail(f"{where}: permissions must be a mapping")
        return
    allowed = {"read", "none"} | ({"write"} if allow_release else set())
    for scope, level in perms.items():
        if level not in allowed and (scope, level, where) not in EXTRA_WRITE_ALLOWLIST:
            rep.fail(f"{where}: permission `{scope}: {level}` exceeds policy")


_MATRIX_EXPR_RE = re.compile(r"^\$\{\{\s*matrix\.([A-Za-z0-9_-]+)\s*\}\}$")


def _resolve_matrix_runners(expr: str, strategy: object) -> list[object] | None:
    m = _MATRIX_EXPR_RE.match(expr.strip())
    if m is None:
        return None
    key = m.group(1)
    matrix = strategy.get("matrix") if isinstance(strategy, dict) else None
    if not isinstance(matrix, dict):
        return None
    resolved: list[object] = []
    if key in matrix:
        val = matrix[key]
        if isinstance(val, list):
            resolved.extend(val)
        else:
            resolved.append(val)
    include = matrix.get("include")
    if isinstance(include, list):
        for item in include:
            if isinstance(item, dict) and key in item:
                resolved.append(item[key])
    return resolved if resolved else None


def _check_runner_item(rep: Report, where: str, item: object, strategy: object) -> None:
    if not isinstance(item, str):
        rep.fail(f"{where}: runner `{item}` not in GitHub-hosted allowlist")
        return
    if item.startswith("${{"):
        expanded = _resolve_matrix_runners(item, strategy)
        if expanded is None:
            rep.fail(f"{where}: runner expression `{item}` cannot be resolved to hosted allowlist")
            return
        for cand in expanded:
            if not isinstance(cand, str) or cand not in HOSTED_RUNNERS:
                rep.fail(f"{where}: matrix runner `{cand}` not in GitHub-hosted allowlist")
        return
    if item not in HOSTED_RUNNERS:
        rep.fail(f"{where}: runner `{item}` not in GitHub-hosted allowlist")


def check_runner(rep: Report, where: str, runs_on: object, strategy: object = None) -> None:
    if isinstance(runs_on, str):
        _check_runner_item(rep, where, runs_on, strategy)
    elif isinstance(runs_on, list):
        for r in runs_on:
            _check_runner_item(rep, where, r, strategy)


def check_workflow(rep: Report, rel: str, doc: object) -> None:
    if not isinstance(doc, dict):
        rep.fail(f"{rel}: top level must be a mapping")
        return
    if not any(k in doc for k in ("on", True, "true")):
        rep.fail(f"{rel}: missing `on:` triggers")
    allow_release = rel in RELEASE_WORKFLOWS_WRITE_ALLOWLIST
    perms = doc.get("permissions")
    if not isinstance(perms, dict) or perms.get("contents") not in (
        ("read", "write") if allow_release else ("read",)
    ):
        rep.fail(f"{rel}: explicit least-privilege `permissions` required")
    check_permissions(rep, rel, perms, allow_release)
    conc = doc.get("concurrency")
    cip = conc.get("cancel-in-progress") if isinstance(conc, dict) else None
    site_pr_only = (
        rel.endswith("workflows/site.yml") and cip == "${{ github.event_name == 'pull_request' }}"
    )
    if not (cip is (not allow_release) or site_pr_only):
        rep.fail(f"{rel}: `concurrency` `cancel-in-progress` must be {not allow_release}")
    jobs = doc.get("jobs")
    if not isinstance(jobs, dict) or not jobs:
        rep.fail(f"{rel}: no jobs")
        return
    on_cfg = doc.get("on", doc.get(True))
    uses_prt = (
        on_cfg == "pull_request_target"
        or (isinstance(on_cfg, list) and "pull_request_target" in on_cfg)
        or (isinstance(on_cfg, dict) and "pull_request_target" in on_cfg)
    )
    for jid, job in jobs.items():
        if not isinstance(job, dict):
            rep.fail(f"{rel}: job `{jid}` must be a mapping")
            continue
        check_permissions(rep, f"{rel}:{jid}", job.get("permissions"), allow_release)
        check_runner(rep, f"{rel}:{jid}", job.get("runs-on"), job.get("strategy"))
        if "timeout-minutes" not in job:
            rep.fail(f"{rel}: job `{jid}` lacks `timeout-minutes`")
        if allow_release and jid.startswith("publish"):
            cond = str(job.get("if", ""))
            if "github.event_name == 'push'" not in cond:
                rep.fail(f"{rel}:{jid}: publish job must guard on `github.event_name == 'push'`")
        for step in job.get("steps", []) or []:
            uses = step.get("uses", "") if isinstance(step, dict) else ""
            if uses_prt and uses.startswith("actions/checkout"):
                rep.fail(f"{rel}:{jid}: `pull_request_target` workflow must not run `{uses}`")
            if allow_release and uses.startswith("actions/cache"):
                rep.fail(f"{rel}:{jid}: release workflow must not use `{uses}`")
            with_cfg = step.get("with") if isinstance(step, dict) else None
            if (
                allow_release
                and isinstance(with_cfg, dict)
                and "type=gha" in str(with_cfg.get("cache-from", ""))
            ):
                rep.fail(f"{rel}:{jid}: release workflow must not restore GHA BuildKit cache")
            if (
                uses
                and not uses.startswith("./")
                and ("@" not in uses or not SHA40_RE.match(uses.rsplit("@", 1)[1]))
            ):
                rep.fail(f"{rel}:{jid}: action `{uses}` must pin a 40-char commit SHA")
    if rel.endswith("workflows/ci.yml"):
        summary = jobs.get("ci-summary")
        if not isinstance(summary, dict):
            rep.fail(f"{rel}: aggregator job `ci-summary` is required")
            return
        needs = summary.get("needs") or []
        needs = [needs] if isinstance(needs, str) else needs
        missing = sorted(set(jobs) - {"ci-summary"} - set(needs))
        if missing:
            rep.fail(f"{rel}: `ci-summary.needs` misses job(s) {missing}")
        if "always()" not in str(summary.get("if", "")):
            rep.fail(f"{rel}: `ci-summary` must run with `if: always()`")


def cmd_config(root: Path) -> int:
    rep = Report("config")
    for rel in REQUIRED_ROOT_FILES:
        if not (root / rel).is_file():
            rep.fail(f"required file missing: {rel}")
    tomls = [root / p for p in REQUIRED_ROOT_FILES if p.endswith((".toml", ".lock"))]
    tomls += [
        root / p
        for p in (
            "format/rust/Cargo.toml",
            "format/python/pyproject.toml",
            "quant/pyproject.toml",
            "eval/pyproject.toml",
            "python/erallm/pyproject.toml",
        )
    ]
    tomls += sorted((root / "runtime/crates").glob("*/Cargo.toml"))
    n_toml = 0
    for path in tomls:
        if not path.is_file():
            continue
        try:
            with path.open("rb") as fh:
                tomllib.load(fh)
            n_toml += 1
        except tomllib.TOMLDecodeError as exc:
            rep.fail(f"{path.relative_to(root)}: invalid TOML: {exc}")
    ymls = sorted(p for p in (root / ".github").rglob("*") if p.suffix in (".yml", ".yaml"))
    ymls += [root / p for p in (".pre-commit-config.yaml", "CITATION.cff") if (root / p).is_file()]
    for path in ymls:
        rel = str(path.relative_to(root))
        try:
            doc = load_yaml(path)
        except Exception as exc:
            rep.fail(f"{rel}: invalid YAML: {exc}")
            continue
        if "/workflows/" in "/" + rel:
            check_workflow(rep, rel, doc)
    if n_toml < 10:
        rep.fail(f"unexpectedly low TOML count ({n_toml} < 10)")
    return rep.finish(f"{n_toml} TOML + {len(ymls)} YAML files parsed, workflow policy verified")


def read_tsv(path: Path) -> list[list[str]]:
    rows = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if line:
            rows.append(line.split())
    return rows


def iter_dep_tables(manifest: dict[str, object]):
    for section in DEP_SECTIONS:
        yield section, manifest.get(section, {}) or {}
    targets = manifest.get("target", {}) or {}
    if isinstance(targets, dict):
        for target_cfg in targets.values():
            if isinstance(target_cfg, dict):
                for section in DEP_SECTIONS:
                    yield section, target_cfg.get(section, {}) or {}


def expand_members(root: Path, member_globs: list[str]) -> dict[str, str]:
    members: dict[str, str] = {}
    for pattern in member_globs:
        matches = sorted(root.glob(pattern)) if "*" in pattern else [root / pattern]
        for m in matches:
            if (m / "Cargo.toml").is_file():
                with (m / "Cargo.toml").open("rb") as fh:
                    pkg = tomllib.load(fh).get("package", {}).get("name")
                if pkg:
                    members[str(pkg)] = str(m.relative_to(root))
    return members


def doc_layers(doc: Path) -> dict[str, int]:
    found: dict[str, int] = {}
    for line in doc.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\|\s*\*{0,2}L(\d+)\*{0,2}\s*\|", line)
        if m:
            cols = line.split("|")
            crates_col = cols[2] if len(cols) > 2 else ""
            for crate in re.findall(r"`(erallm(?:-[a-z0-9-]+)?)`", crates_col):
                found[crate] = int(m.group(1))
    return found


def check_dag(
    root: Path,
    layers_tsv: Path,
    arch_doc: Path | None,
    use_cargo_metadata: bool = False,
) -> Report:
    rep = Report("dag")
    layers: dict[str, int] = {}
    for row in read_tsv(layers_tsv):
        if len(row) != 2 or not row[1].isdigit():
            rep.fail(f"{layers_tsv.name}: malformed row {row}")
            continue
        layers[row[0]] = int(row[1])

    with (root / "Cargo.toml").open("rb") as fh:
        ws = tomllib.load(fh).get("workspace", {})
    members = expand_members(root, list(ws.get("members", [])))
    if set(members) != set(layers):
        rep.fail(
            f"workspace members vs {layers_tsv.name} mismatch: "
            f"unlayered={sorted(set(members) - set(layers))} stale={sorted(set(layers) - set(members))}"
        )

    max_layer = max(layers.values(), default=0)
    edges: dict[str, set[str]] = {c: set() for c in members}
    n_edges = 0
    for crate, rel in sorted(members.items()):
        with (root / rel / "Cargo.toml").open("rb") as fh:
            manifest = tomllib.load(fh)
        if use_cargo_metadata:
            lints = manifest.get("lints", {})
            if not (isinstance(lints, dict) and lints.get("workspace") is True):
                rep.fail(f"{rel}: missing `[lints] workspace = true`")
        for section, table in iter_dep_tables(manifest):
            if not isinstance(table, dict):
                continue
            for key, spec in table.items():
                dep = spec.get("package", key) if isinstance(spec, dict) else key
                if dep not in members:
                    continue
                n_edges += 1
                if not (isinstance(spec, dict) and spec.get("workspace") is True):
                    rep.fail(f"{crate} -> {dep} ({section}): use `{key} = {{ workspace = true }}`")
                if dep == crate:
                    rep.fail(f"{crate} depends on itself ({section})")
                    continue
                edges[crate].add(dep)
                lc, ld = layers.get(crate), layers.get(dep)
                if lc is None or ld is None:
                    continue
                if ld == max_layer and max_layer > 0:
                    rep.fail(f"adapter sink violation: {crate} (L{lc}) -> {dep} (L{ld})")
                if section == "dev-dependencies":
                    if ld > lc:
                        rep.fail(f"upward dev edge {crate} (L{lc}) -> {dep} (L{ld})")
                elif ld >= lc:
                    rep.fail(f"non-downward {section} edge {crate} (L{lc}) -> {dep} (L{ld})")

    if use_cargo_metadata:
        meta = json.loads(
            subprocess.check_output(
                ["cargo", "metadata", "--locked", "--all-features", "--format-version", "1"],
                cwd=root,
            )
        )
        ws_ids = set(meta["workspace_members"])
        id_to_name = {p["id"]: p["name"] for p in meta["packages"] if p["id"] in ws_ids}
        if set(id_to_name.values()) != set(layers):
            rep.fail(f"cargo metadata packages {sorted(id_to_name.values())} != {sorted(layers)}")
        for node in meta["resolve"]["nodes"]:
            if node["id"] not in ws_ids:
                continue
            src = id_to_name[node["id"]]
            for dep in node["deps"]:
                if dep["pkg"] not in ws_ids:
                    continue
                dst = id_to_name[dep["pkg"]]
                for dk in dep["dep_kinds"]:
                    kind = dk.get("kind") or "normal"
                    lc, ld = layers.get(src), layers.get(dst)
                    if lc is None or ld is None:
                        continue
                    if kind == "dev" and ld > lc:
                        rep.fail(f"cargo metadata upward dev edge {src} (L{lc}) -> {dst} (L{ld})")
                    elif kind != "dev" and ld >= lc:
                        rep.fail(
                            f"cargo metadata non-downward {kind} edge {src} (L{lc}) -> {dst} (L{ld})"
                        )

    color = {c: 0 for c in edges}
    cycles: list[str] = []
    for start in sorted(edges):
        if color[start]:
            continue
        stack = [(start, iter(sorted(edges[start])))]
        color[start] = 1
        path = [start]
        while stack:
            node, it = stack[-1]
            nxt = next(it, None)
            if nxt is None:
                color[node] = 2
                stack.pop()
                path.pop()
            elif color.get(nxt, 2) == 1:
                cycles.append(" -> ".join([*path[path.index(nxt) :], nxt]))
            elif color.get(nxt) == 0:
                color[nxt] = 1
                path.append(nxt)
                stack.append((nxt, iter(sorted(edges[nxt]))))
    for cyc in cycles[:3]:
        rep.fail(f"dependency cycle: {cyc}")

    if arch_doc is not None:
        documented = doc_layers(arch_doc)
        if documented != layers:
            rep.fail(f"{arch_doc.name} layer table out of sync: doc={documented} tsv={layers}")

    rep.summary = (
        f"{len(members)} crates, {n_edges} edges, layers L0..L{max_layer}, acyclic={not cycles}"
    )
    return rep


def cmd_dag(root: Path) -> int:
    rep = check_dag(
        root,
        root / "scripts/crate_layers.tsv",
        root / "docs/ARCHITECTURE.md",
        use_cargo_metadata=True,
    )
    return rep.finish(rep.summary)


def cmd_forbid_unsafe(root: Path) -> int:
    rep = Report("forbid-unsafe")
    for rel in FORBID_UNSAFE_ROOTS:
        p = root / rel
        if not p.is_file():
            rep.fail(f"missing crate root {rel}")
            continue
        if "#![forbid(unsafe_code)]" not in p.read_text(encoding="utf-8"):
            rep.fail(f"{rel}: missing `#![forbid(unsafe_code)]`")
    return rep.finish(f"{len(FORBID_UNSAFE_ROOTS)} safe crates verified")


def cmd_no_python(root: Path) -> int:
    rep = Report("no-python")
    rt_dir = root / "runtime"
    if not rt_dir.is_dir():
        rep.fail("missing runtime/ directory")
        return rep.finish("runtime/ missing")
    for p in sorted(rt_dir.rglob("*.py")):
        if "target" not in p.relative_to(rt_dir).parts:
            rep.fail(f"Python file forbidden under runtime/: {p.relative_to(root)}")
    patterns = (
        re.compile(r"\bimport\s+tor" + r"ch\b"),
        re.compile(r"\bimport\s+tri" + r"ton\b"),
        re.compile(r"\bpy" + r"o3\b"),
        re.compile(r"Command::new\(\s*\"py" + r"thon"),
    )
    scanned = 0
    for p in sorted(rt_dir.rglob("*")):
        if not p.is_file() or "target" in p.relative_to(rt_dir).parts:
            continue
        if p.suffix not in (".rs", ".toml", ".h", ".cuh", ".c", ".cpp", ".cu", ".metal"):
            continue
        scanned += 1
        txt = p.read_text(errors="ignore")
        for pat in patterns:
            m = pat.search(txt)
            if m:
                rep.fail(f"{p.relative_to(root)}: forbidden Python ref `{m.group(0)}`")
    if scanned < 6:
        rep.fail(f"runtime/ scanned file floor failed ({scanned} < 6)")
    return rep.finish(f"{scanned} files scanned under runtime/, 0 Python/PyTorch refs")


def _extract_str_literal(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _extract_str_literal(node.left)
        right = _extract_str_literal(node.right)
        if left is not None and right is not None:
            return left + right
    return None


def _dynamic_import_targets(node: ast.Call, import_mod_aliases: set[str]) -> list[str]:
    is_dyn = (
        isinstance(node.func, ast.Name)
        and node.func.id in ({"__import__", "import_module"} | import_mod_aliases)
    ) or (isinstance(node.func, ast.Attribute) and node.func.attr == "import_module")
    if not is_dyn:
        return []
    targets: list[str] = []
    arg_nodes: list[ast.AST] = []
    if node.args:
        arg_nodes.append(node.args[0])
        if len(node.args) >= 2:
            arg_nodes.append(node.args[1])
    for kw in node.keywords:
        if kw.arg in ("name", "package"):
            arg_nodes.append(kw.value)
    for arg in arg_nodes:
        val = _extract_str_literal(arg)
        if val:
            stripped = val.lstrip(".")
            if stripped:
                targets.append(stripped.split(".")[0])
    return targets


def check_py_imports(root: Path) -> Report:
    rep = Report("py-imports")
    rules = {
        "format/python/src": {"erallm_format"},
        "quant/src": {"erallm_format", "erallm_quant"},
        "eval/src": {"erallm_format", "erallm_eval"},
    }
    internal_pkgs = {"erallm_format", "erallm_quant", "erallm_eval"}
    priv_mod = "import_" + "prod"
    scanned = 0
    for rel_dir, allowed in rules.items():
        base = root / rel_dir
        if not base.is_dir():
            rep.fail(f"missing Python context dir: {rel_dir}")
            continue
        for py in sorted(base.rglob("*.py")):
            scanned += 1
            tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
            import_mod_aliases: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module == "importlib":
                    for a in node.names:
                        if a.name == "import_module":
                            import_mod_aliases.add(a.asname or a.name)
            for node in ast.walk(tree):
                mods: list[str] = []
                if isinstance(node, ast.Import):
                    mods = [a.name.split(".")[0] for a in node.names]
                elif isinstance(node, ast.ImportFrom):
                    if node.module:
                        mods.append(node.module.split(".")[0])
                    mods.extend(a.name.split(".")[0] for a in node.names if a.name != "*")
                elif isinstance(node, ast.Call):
                    mods = _dynamic_import_targets(node, import_mod_aliases)
                for mod in mods:
                    if mod in internal_pkgs and mod not in allowed:
                        rep.fail(f"{py.relative_to(root)}: forbidden cross-context import `{mod}`")
                    if rel_dir.startswith("quant/") and mod == priv_mod:
                        rep.fail(f"{py.relative_to(root)}: private `{priv_mod}` forbidden")
    if scanned < 3:
        rep.fail(f"py-imports scanned floor failed ({scanned} < 3)")
    rep.summary = f"{scanned} Python modules verified against bounded-context import rules"
    return rep


def cmd_py_imports(root: Path) -> int:
    rep = check_py_imports(root)
    return rep.finish(rep.summary)


def _count_lines(raw: bytes) -> int:
    # Count LF-terminated lines (incl. CRLF) plus any nonempty trailing fragment after the last LF.
    return raw.count(b"\n") + (1 if raw and not raw.endswith(b"\n") else 0)


def check_filesize(root: Path, budget_tsv: Path) -> Report:
    rep = Report("filesize")
    for row in read_tsv(budget_tsv):
        rep.fail(f"{budget_tsv.name}: allowlist entry `{' '.join(row)}` forbidden (0 exceptions)")
    scan_roots = [root / d for d in ("format", "quant", "runtime", "eval", "python", "scripts")]
    n_files = 0
    max_lines = 0
    max_rel = ""
    for sr in scan_roots:
        if not sr.is_dir():
            rep.fail(f"missing scan root {sr.relative_to(root)}")
            continue
        for p in sorted(sr.rglob("*")):
            if not p.is_file() or p.suffix not in SOURCE_EXTS:
                continue
            rel_parts = p.relative_to(root).parts
            if any(x in rel_parts for x in ("target", ".venv", "__pycache__")):
                continue
            n_files += 1
            lines = _count_lines(p.read_bytes())
            rel = str(p.relative_to(root))
            if lines > max_lines:
                max_lines, max_rel = lines, rel
            if lines > HARD_MAX_LINES:
                rep.fail(f"{rel}: {lines} lines > hard max {HARD_MAX_LINES}")
    if n_files < 10:
        rep.fail(f"filesize scanned floor failed ({n_files} < 10)")
    rep.summary = f"{n_files} source files, max {max_lines} ({max_rel}), hard max {HARD_MAX_LINES}"
    return rep


def cmd_filesize(root: Path) -> int:
    rep = check_filesize(root, root / "scripts/file_size_budget.tsv")
    return rep.finish(rep.summary)


def check_privacy_and_policy(root: Path) -> Report:
    rep = Report("privacy")
    # Structural patterns shared with commit_check.py (no literal personal usernames/hostnames).
    t_tok = "/" + "tmp"
    tmp_re = re.compile(rf"{t_tok}/|[\"']{t_tok}[\"']|temp_" + r"dir\(|mk" + r"temp|TMP" + r"DIR")
    gpu_ci_re = re.compile(
        r"--" + r"ignored|--include-" + r"ignored|self-" + r"hosted|nvidia-" + r"smi|--gp" + r"us\b"
    )
    review_tag_re = re.compile(
        r"(?:^|[^A-Za-z0-9])(?:As"
        + r"tra\s+R\d+|Rou"
        + r"nd\s+\d+\s+\[P\d+|rou"
        + r"nd[ _-]*\d+[ _-]+(?:adversarial[ _-]+)?(?:review|regressions?)"
        + r"|r\d+(?:[_-]r\d+)*[ _-]+(?:review|regressions?)"
        + r"|r\d+[ _-]+(?:blocker|major|medium|high|minor)\d*)(?![A-Za-z0-9])",
        re.IGNORECASE,
    )
    source_exts = {".rs", ".py", ".h", ".c", ".cpp", ".cu", ".cuh"}
    pub_surface_files = {
        "README.md",
        "ROADMAP.md",
        "quant/src/erallm_quant/presets/public_presets.json",
    }
    skip_dirs = {
        ".git",
        "target",
        ".venv",
        "__pycache__",
        ".agents",
        ".ruff_cache",
        ".pytest_cache",
        ".pytest_tmp",
        ".mypy_cache",
    }
    scanned = 0
    for dirpath, dirnames, filenames in os.walk(root):
        cur = Path(dirpath)
        rel_dir = () if cur == root else cur.relative_to(root).parts
        dirnames[:] = sorted(
            d
            for d in dirnames
            if d not in skip_dirs
            and not (rel_dir == ("website",) and d in WEBSITE_GENERATED_SUBDIRS)
        )
        for fname in sorted(filenames):
            p = cur / fname
            rel = str(p.relative_to(root))
            # In a linked worktree `.git` is a file that holds an absolute path.
            if rel == ".git" or p.suffix in (".bin", ".png", ".jpg", ".pdf", ".lock"):
                continue
            scanned += 1
            txt = p.read_text(errors="ignore")
            # Skip policy documentation mentioning pattern classes in prose.
            is_doc = rel.endswith(".md")
            if not is_doc:
                for label, pat in STRUCTURAL_PRIVACY_PATTERNS:
                    m = pat.search(txt)
                    if m:
                        rep.fail(f"{rel}: structural privacy violation ({label}): `{m.group(0)}`")
                if rel != "scripts/hygiene_checks.py":
                    m_tmp = tmp_re.search(txt)
                    if m_tmp:
                        rep.fail(f"{rel}: forbidden temp-dir usage `{m_tmp.group(0)}`")
                if (
                    p.suffix in source_exts
                    and rel not in ("scripts/hygiene_checks.py", "scripts/_hygiene_selftest.py")
                    and (m_rev := review_tag_re.search(txt))
                ):
                    rep.fail(f"{rel}: historical review tag `{m_rev.group(0)}` in source")
            if rel.startswith(".github/workflows/"):
                m_gpu = gpu_ci_re.search(txt)
                if m_gpu:
                    rep.fail(f"{rel}: forbidden GPU/self-hosted CI trigger `{m_gpu.group(0)}`")
            if (
                rel in pub_surface_files
                or (rel.startswith("docs/hf_model_cards/") and rel.endswith(".md"))
                or (rel.startswith("runtime/crates/erallm/tests/") and rel.endswith(".txt"))
            ):
                m_pub = PUBLIC_CODENAME_RE.search(txt)
                if m_pub:
                    rep.fail(
                        f"{rel}: internal codename leaked on public surface `{m_pub.group(0)}`"
                    )
    if scanned < 20:
        rep.fail(f"privacy scanned floor failed ({scanned} < 20)")
    rep.summary = (
        f"{scanned} tracked/text files verified (structural privacy, zero-tmp, zero-GPU-CI)"
    )
    return rep


def cmd_privacy(root: Path) -> int:
    rep = check_privacy_and_policy(root)
    return rep.finish(rep.summary)


def cmd_self_test(root: Path) -> int:
    from _hygiene_selftest import run_hygiene_self_test

    return run_hygiene_self_test(root)


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__)
        return 2
    cmd, root = argv[1], Path(argv[2]).resolve()
    handlers = {
        "config": cmd_config,
        "dag": cmd_dag,
        "forbid-unsafe": cmd_forbid_unsafe,
        "no-python": cmd_no_python,
        "py-imports": cmd_py_imports,
        "filesize": cmd_filesize,
        "privacy": cmd_privacy,
        "self-test": cmd_self_test,
    }
    if cmd not in handlers:
        print(__doc__)
        return 2
    return handlers[cmd](root)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
