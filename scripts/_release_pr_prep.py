"""Strict release-prep PR verification & atomic staging helpers for `scripts/release.py`."""

from __future__ import annotations

import contextlib
import copy
import datetime as dt
import json
import os
import shutil
import subprocess
import tempfile
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import Any

from _release_parsers import parse_citation_date
from _release_surfaces import (
    LIVE_CRATES,
    MANAGED_SURFACE_FILES,
    UNVERSIONED_STATIC_FILES,
    plan_surface_edits,
)

STAGE_SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        "target",
        ".venv",
        "node_modules",
        ".pytest_tmp",
        ".ruff_cache",
        ".pytest_cache",
        ".mypy_cache",
        "__pycache__",
        ".void",
        ".cloudflare",
    }
)
LOCK_UV_PACKAGES: tuple[str, ...] = (
    "erallm-workspace",
    "erallm-format",
    "erallm-quant",
    "erallm-eval",
)


def _git_out(root: Path, *args: str) -> tuple[int, str, str]:
    proc = subprocess.run(
        ["git", "-C", str(root), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode, proc.stdout, proc.stderr


def _git_show_bytes(root: Path, ref: str, rel: str) -> bytes | None:
    proc = subprocess.run(
        ["git", "-C", str(root), "show", f"{ref}:{rel}"],
        capture_output=True,
        text=False,
        check=False,
    )
    return proc.stdout if proc.returncode == 0 else None


def _git_show(root: Path, ref: str, rel: str) -> str | None:
    raw = _git_show_bytes(root, ref, rel)
    return raw.decode("utf-8") if raw is not None else None


def _git_ls_dir(root: Path, ref: str, rel_dir: str) -> list[str]:
    rc, out, _ = _git_out(root, "ls-tree", "-r", "--name-only", ref, rel_dir)
    if rc != 0:
        return []
    return sorted(ln.strip() for ln in out.splitlines() if ln.strip())


def _norm_cargo_pkg(pkg: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(pkg)
    if out.get("name") in LIVE_CRATES and "source" not in out:
        out["version"] = "<WORKSPACE_VER>"
    return out


def _norm_uv_pkg(pkg: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(pkg)
    src = out.get("source")
    is_ws = (
        out.get("name") in LOCK_UV_PACKAGES
        and isinstance(src, dict)
        and ("editable" in src or "virtual" in src)
    )
    if is_ws:
        out["version"] = "<WORKSPACE_VER>"
        meta = out.get("metadata")
        if isinstance(meta, dict) and isinstance(meta.get("requires-dist"), list):
            for req in meta["requires-dist"]:
                if (
                    isinstance(req, dict)
                    and req.get("name") in LOCK_UV_PACKAGES
                    and "specifier" in req
                ):
                    req["specifier"] = "<INTERNAL_SPEC>"
    return out


def _canon_pkgs(pkgs: list[Any], norm_fn: Callable[[dict[str, Any]], dict[str, Any]]) -> list[str]:
    out = [json.dumps(norm_fn(p), sort_keys=True) for p in pkgs if isinstance(p, dict)]
    out.sort()
    return out


def _check_cargo_lock(base_raw: str | None, head_raw: str | None, ver_s: str) -> list[str]:
    if base_raw is None or head_raw is None:
        return ["Cargo.lock: missing in base or head (both lockfiles are required)"]
    try:
        base_doc = tomllib.loads(base_raw)
        head_doc = tomllib.loads(head_raw)
    except tomllib.TOMLDecodeError as exc:
        return [f"Cargo.lock: invalid TOML: {exc}"]
    errors: list[str] = []
    if {k: v for k, v in base_doc.items() if k != "package"} != {
        k: v for k, v in head_doc.items() if k != "package"
    }:
        errors.append("Cargo.lock: top-level metadata changed")
    base_pkgs = base_doc.get("package", [])
    head_pkgs = head_doc.get("package", [])
    if not isinstance(base_pkgs, list) or not isinstance(head_pkgs, list):
        return ["Cargo.lock: `package` must be a list"]
    ws_head = {
        p.get("name"): p.get("version")
        for p in head_pkgs
        if isinstance(p, dict) and "source" not in p
    }
    for crate in LIVE_CRATES:
        if ws_head.get(crate) != ver_s:
            errors.append(
                f"Cargo.lock: workspace package `{crate}` version `{ws_head.get(crate)}` != `{ver_s}`"
            )
    if _canon_pkgs(base_pkgs, _norm_cargo_pkg) != _canon_pkgs(head_pkgs, _norm_cargo_pkg):
        errors.append(
            "Cargo.lock: contains non-workspace dependency changes (only workspace crate versions may change)"
        )
    return errors


def _check_uv_lock(base_raw: str | None, head_raw: str | None, ver_s: str) -> list[str]:
    if base_raw is None or head_raw is None:
        return ["uv.lock: missing in base or head (both lockfiles are required)"]
    try:
        base_doc = tomllib.loads(base_raw)
        head_doc = tomllib.loads(head_raw)
    except tomllib.TOMLDecodeError as exc:
        return [f"uv.lock: invalid TOML: {exc}"]
    errors: list[str] = []
    if {k: v for k, v in base_doc.items() if k != "package"} != {
        k: v for k, v in head_doc.items() if k != "package"
    }:
        errors.append("uv.lock: top-level metadata changed")
    base_pkgs = base_doc.get("package", [])
    head_pkgs = head_doc.get("package", [])
    if not isinstance(base_pkgs, list) or not isinstance(head_pkgs, list):
        return ["uv.lock: `package` must be a list"]
    ws_head = {
        p.get("name"): p.get("version")
        for p in head_pkgs
        if isinstance(p, dict)
        and isinstance(p.get("source"), dict)
        and ("editable" in p["source"] or "virtual" in p["source"])
    }
    for pkg in LOCK_UV_PACKAGES:
        if ws_head.get(pkg) != ver_s:
            errors.append(
                f"uv.lock: workspace package `{pkg}` version `{ws_head.get(pkg)}` != `{ver_s}`"
            )
    if _canon_pkgs(base_pkgs, _norm_uv_pkg) != _canon_pkgs(head_pkgs, _norm_uv_pkg):
        errors.append(
            "uv.lock: contains non-workspace dependency changes (only workspace package versions may change)"
        )
    return errors


def _check_lockfile_versions(
    base_cargo_lock: str | None,
    head_cargo_lock: str | None,
    base_uv_lock: str | None,
    head_uv_lock: str | None,
    ver_s: str,
) -> list[str]:
    return [
        *_check_cargo_lock(base_cargo_lock, head_cargo_lock, ver_s),
        *_check_uv_lock(base_uv_lock, head_uv_lock, ver_s),
    ]


def verify_release_prep_pr(
    rel_mod: Any,
    root: Path,
    base: str,
    head: str,
    changed: list[str],
) -> tuple[bool, str]:
    """Return `(is_valid_release_prep, message)` for strict release-prep PR auto-exemption.

    Never exempts by PR title, branch name, or fragment deletion alone. Requires:
    1. Non-empty valid changesets at `merge-base(base, head)` computing exact `target_ver`.
    2. Exact full deletion of all base changesets with zero changesets remaining at `head`.
    3. Diff paths strictly within allowed release-generated paths + consumed changesets.
    4. Exact byte-for-byte match of EVERY non-lockfile allowed file at `head` against the
       deterministic output generated from `base` + `base` changesets + `head_date`.
    5. Both `Cargo.lock` and `uv.lock` present, valid, bumped to `target_ver`, and carrying
       zero third-party dependency additions, removals, or version changes.
    """
    rc_mb, mb_out, _ = _git_out(root, "merge-base", base, head)
    base_ref = mb_out.strip() if rc_mb == 0 and mb_out.strip() else base

    base_cs_rels = [
        p
        for p in _git_ls_dir(root, base_ref, ".changesets")
        if p.endswith(".md") and p != ".changesets/README.md"
    ]
    if not base_cs_rels:
        return False, ""

    base_cargo = _git_show(root, base_ref, "Cargo.toml")
    if base_cargo is None:
        return False, "cannot read Cargo.toml at base"
    base_ver, base_cargo_errs = rel_mod._validate_cargo_toml(base_cargo)
    if base_ver is None or base_cargo_errs:
        return False, "invalid Cargo.toml at base"

    base_changesets = []
    for cs_rel in base_cs_rels:
        if len(Path(cs_rel).parts) != 2 or not rel_mod.SLUG_RE.match(Path(cs_rel).stem):
            return False, f"invalid base changeset filename `{cs_rel}`"
        raw = _git_show(root, base_ref, cs_rel)
        if raw is None:
            return False, f"unreadable base changeset `{cs_rel}`"
        try:
            base_changesets.append(rel_mod.parse_changeset_text(raw, cs_rel, Path(cs_rel)))
        except ValueError as exc:
            return False, f"invalid base changeset `{cs_rel}`: {exc}"

    target_ver = rel_mod.compute_next_version(base_ver, base_changesets)
    if target_ver is None:
        return (
            False,
            "base changesets compute no version bump (manual override requires maintainer label)",
        )

    allowed_paths = {
        "Cargo.toml",
        "Cargo.lock",
        "uv.lock",
        "CITATION.cff",
        "CHANGELOG.md",
        *rel_mod.PYPROJECT_FILES,
        *rel_mod.INIT_VERSION_FILES,
        *MANAGED_SURFACE_FILES,
        *base_cs_rels,
    }
    if extra := sorted(set(changed) - allowed_paths):
        sample = ", ".join(extra[:5]) + ("..." if len(extra) > 5 else "")
        return (
            False,
            f"release-prep PR contains non-release file(s) ({sample}); add a changeset or split changes",
        )

    head_cs_rels = [
        p
        for p in _git_ls_dir(root, head, ".changesets")
        if p.endswith(".md") and p != ".changesets/README.md"
    ]
    if head_cs_rels:
        return (
            False,
            f"release-prep PR must consume all base changesets; remaining: {', '.join(head_cs_rels)}",
        )

    head_cff = _git_show(root, head, "CITATION.cff")
    if head_cff is None:
        return False, "missing CITATION.cff at head"
    try:
        head_date = parse_citation_date(head_cff, "CITATION.cff")
        if not rel_mod.ISO_DATE_RE.fullmatch(head_date):
            raise ValueError(f"invalid ISO date `{head_date}`")
        dt.date.fromisoformat(head_date)
    except ValueError as exc:
        return False, f"invalid head CITATION.cff date-released: {exc}"

    # Materialize base files and regenerate deterministic release-prep contents, then compare
    # every non-lockfile allowed path byte-for-byte against `head`.
    gen_files = sorted(
        {
            "Cargo.toml",
            "CITATION.cff",
            "CHANGELOG.md",
            *rel_mod.PYPROJECT_FILES,
            *rel_mod.INIT_VERSION_FILES,
            *MANAGED_SURFACE_FILES,
        }
    )
    head_cards = [p for p in _git_ls_dir(root, head, "docs/hf_model_cards") if p.endswith(".md")]
    with tempfile.TemporaryDirectory() as td:
        base_stage = Path(td) / "base"
        head_stage = Path(td) / "head"
        (base_stage / ".changesets").mkdir(parents=True, exist_ok=True)
        (head_stage / ".changesets").mkdir(parents=True, exist_ok=True)
        for rel in gen_files:
            base_blob = _git_show_bytes(root, base_ref, rel)
            if base_blob is None:
                return False, f"missing `{rel}` at base"
            dst = base_stage / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(base_blob)

        try:
            planned = rel_mod._plan_manifest_edits(base_stage, target_ver, head_date)
            cl_p, cl_txt, _ = rel_mod._plan_changelog_edit(
                base_stage, target_ver, head_date, base_changesets
            )
            planned[cl_p] = cl_txt
            planned.update(plan_surface_edits(base_stage, target_ver))
        except ValueError as exc:
            return False, f"cannot regenerate deterministic release-prep output from base: {exc}"

        expected_by_rel = {str(p.relative_to(base_stage)): txt for p, txt in planned.items()}
        for rel, exp_txt in sorted(expected_by_rel.items()):
            head_raw = _git_show_bytes(root, head, rel)
            if head_raw != exp_txt.encode("utf-8"):
                return (
                    False,
                    f"`{rel}` at head does not match deterministic release-prep output for "
                    f"{target_ver} ({head_date})",
                )

        for rel in sorted({*gen_files, *UNVERSIONED_STATIC_FILES, *head_cards}):
            raw_b = _git_show_bytes(root, head, rel)
            if raw_b is None:
                continue
            dst = head_stage / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(raw_b)

        _, _, errs = rel_mod._inspect_repo(head_stage, expect_tag=f"v{target_ver}")
        if errs:
            return False, f"release-prep head check failed: {'; '.join(errs[:3])}"

        lock_errs = _check_lockfile_versions(
            _git_show(root, base_ref, "Cargo.lock"),
            _git_show(root, head, "Cargo.lock"),
            _git_show(root, base_ref, "uv.lock"),
            _git_show(root, head, "uv.lock"),
            str(target_ver),
        )
        if lock_errs:
            return False, f"lockfile mismatch: {'; '.join(lock_errs[:3])}"

    return (
        True,
        f"valid release-prep PR ({base_ver} -> {target_ver}, consumed {len(base_changesets)} changeset(s))",
    )


def _ignore_stage_entries(_src: str, names: list[str]) -> set[str]:
    return {n for n in names if n in STAGE_SKIP_DIRS}


def _read_opt_text(path: Path) -> str | None:
    return path.read_text(encoding="utf-8") if path.is_file() else None


def _write_unique_staging(dst_f: Path, data: bytes) -> Path:
    dst_f.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_s = tempfile.mkstemp(prefix=f".{dst_f.name}.", suffix=".tmp", dir=dst_f.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    except Exception:
        with contextlib.suppress(OSError):
            os.unlink(tmp_s)
        raise
    return Path(tmp_s)


def _reserve_same_dir_backup(target: Path) -> Path:
    fd, bak_s = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".bak", dir=target.parent)
    os.close(fd)
    return Path(bak_s)


def stage_and_apply_prepare(
    rel_mod: Any,
    root: Path,
    planned: dict[Path, str],
    changesets: list[Any],
    target: Any,
    *,
    run_locks: bool,
    lock_runner: Callable[[list[str], Path], tuple[int, str]] | None = None,
) -> tuple[bool, list[str]]:
    """Stage edits, lockfile refreshes, and verification in an isolated temp dir before committing.

    Uses unique `mkstemp` staging files and same-directory atomic rename backups for every target
    file and changeset fragment. Any failure rolls back all files and fragments via metadata-only
    `os.replace` inside per-item error handlers so one restore failure never blocks the rest.
    """
    runner = lock_runner or _default_lock_runner
    rel_planned: list[tuple[Path, str]] = [
        (path.relative_to(root), content) for path, content in planned.items()
    ]
    cs_rels = [cs.path.relative_to(root) for cs in changesets]

    with tempfile.TemporaryDirectory() as td:
        stage = Path(td) / "stage"
        shutil.copytree(root, stage, ignore=_ignore_stage_entries, symlinks=True)

        for rel_p, content in rel_planned:
            dst = stage / rel_p
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(content, encoding="utf-8")
        for cs_rel in cs_rels:
            (stage / cs_rel).unlink()

        if run_locks:
            for cmd in (["cargo", "metadata", "--format-version", "1"], ["uv", "lock"]):
                rc, stderr = runner(cmd, stage)
                if rc != 0:
                    return False, [f"ERROR: `{' '.join(cmd)}` failed:\n{stderr}"]
            lock_errs = _check_lockfile_versions(
                _read_opt_text(root / "Cargo.lock"),
                _read_opt_text(stage / "Cargo.lock"),
                _read_opt_text(root / "uv.lock"),
                _read_opt_text(stage / "uv.lock"),
                str(target),
            )
            if lock_errs:
                return False, [f"ERROR: lockfile verification failed: {e}" for e in lock_errs]

        _, post_errs = rel_mod.check_repo(stage, expect_tag=f"v{target}")
        if post_errs:
            return False, post_errs

        # Stage succeeded: commit transactionally with unique staging files and same-dir backups.
        files_to_copy = [rel_p for rel_p, _ in rel_planned]
        if run_locks:
            for lock_name in ("Cargo.lock", "uv.lock"):
                if (stage / lock_name).is_file():
                    files_to_copy.append(Path(lock_name))

        staged: list[tuple[Path, Path]] = []
        backed_up_targets: list[tuple[Path, Path | None]] = []
        backed_up_cs: list[tuple[Path, Path]] = []
        bak_by_target: dict[Path, Path | None] = {}
        pending_bak: Path | None = None
        try:
            # Phase A: write all new contents to unique mkstemp files in target parent dirs.
            for rel_p in files_to_copy:
                dst_f = root / rel_p
                tmp_p = _write_unique_staging(dst_f, (stage / rel_p).read_bytes())
                staged.append((tmp_p, dst_f))

            # Phase B: move existing target files & changeset fragments to unique same-dir backups.
            for _, dst_f in staged:
                if dst_f.is_file():
                    pending_bak = _reserve_same_dir_backup(dst_f)
                    os.replace(dst_f, pending_bak)
                    backed_up_targets.append((dst_f, pending_bak))
                    bak_by_target[dst_f] = pending_bak
                    pending_bak = None
                else:
                    backed_up_targets.append((dst_f, None))
                    bak_by_target[dst_f] = None
            for cs_rel in cs_rels:
                cs_f = root / cs_rel
                pending_bak = _reserve_same_dir_backup(cs_f)
                os.replace(cs_f, pending_bak)
                backed_up_cs.append((cs_f, pending_bak))
                pending_bak = None

            # Phase C: place staged files into target locations via metadata-only os.replace.
            for tmp_p, dst_f in staged:
                os.replace(tmp_p, dst_f)

            # Phase D: re-verify lockfiles against same-dir backups before removing backups.
            if run_locks:
                base_c_bak = bak_by_target.get(root / "Cargo.lock")
                base_u_bak = bak_by_target.get(root / "uv.lock")
                post_lock_errs = _check_lockfile_versions(
                    _read_opt_text(base_c_bak) if base_c_bak is not None else None,
                    _read_opt_text(root / "Cargo.lock"),
                    _read_opt_text(base_u_bak) if base_u_bak is not None else None,
                    _read_opt_text(root / "uv.lock"),
                    str(target),
                )
                if post_lock_errs:
                    raise RuntimeError("; ".join(post_lock_errs))
        except Exception as exc:
            rb_errs: list[str] = []
            if pending_bak is not None:
                with contextlib.suppress(OSError):
                    if pending_bak.exists():
                        os.unlink(pending_bak)
            for tmp_p, _ in staged:
                try:
                    if tmp_p.exists():
                        os.unlink(tmp_p)
                except OSError as rb_exc:
                    rb_errs.append(f"rollback cleanup failed for {tmp_p.name}: {rb_exc}")
            for dst_f, bak_p in reversed(backed_up_targets):
                try:
                    if bak_p is not None:
                        os.replace(bak_p, dst_f)
                    elif dst_f.exists():
                        os.unlink(dst_f)
                except OSError as rb_exc:
                    rb_errs.append(f"rollback restore failed for {dst_f.name}: {rb_exc}")
            for cs_f, bak_p in reversed(backed_up_cs):
                try:
                    os.replace(bak_p, cs_f)
                except OSError as rb_exc:
                    rb_errs.append(f"rollback restore failed for {cs_f.name}: {rb_exc}")
            return False, [
                f"ERROR: failed during release write-back (rolled back): {exc}",
                *rb_errs,
            ]

        # Phase E: transaction succeeded; remove backup files.
        for _, bak_p in backed_up_targets:
            if bak_p is not None:
                with contextlib.suppress(OSError):
                    os.unlink(bak_p)
        for _, bak_p in backed_up_cs:
            with contextlib.suppress(OSError):
                os.unlink(bak_p)

    return True, []


def _default_lock_runner(cmd: list[str], cwd: Path) -> tuple[int, str]:
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=False)
    return proc.returncode, proc.stderr
