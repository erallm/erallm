"""0-GPU unit tests for presets, site precedence, strict write/tmp guards, CLI, and redaction."""

from __future__ import annotations

import ast
import json
import os
import re
import tempfile
import tokenize
from pathlib import Path
from unittest import mock

import pytest

from erallm_quant import cli
from erallm_quant.config import (
    DEFAULT_PUBLIC_PRESETS_PATH,
    GRID_5PAIR_GU4TO5_DN4TO6,
    GRID_9PAIR_GU2TO4_DN2TO4,
    GRID_9PAIR_GU3TO5_DN4TO6,
    PRESETS_DIR,
    SITE_ENV,
    assert_clean_public_text,
    check_cache_write_path,
    check_lock_write_path,
    check_not_tmp,
    check_read_path,
    check_write_path_strict,
    find_forbidden_public_terms,
    load_config,
    load_public_presets,
    parse_config,
    resolve_bpw_preset,
    resolve_site_profile,
)


def _make_site(tmp_path: Path, name: str = "site_a") -> tuple[Path, dict[str, str]]:
    base = tmp_path / name
    sv = {
        "research_root": str(base / "res"),
        "calib_root": str(base / "cal"),
        "lock_path": str(base / "locks" / "quant.lock"),
        "candidate_root": str(base / "out"),
        "cache_root": str(base / "cache"),
    }
    site_obj = {
        "schema_version": 1,
        "name": name,
        "vars": sv,
        "allowed_read_roots": [sv["research_root"], sv["calib_root"]],
        "allowed_write_roots": [sv["candidate_root"], str(base / "locks")],
        "allowed_cache_roots": [sv["cache_root"]],
        "allowed_lock_paths": [sv["lock_path"]],
    }
    sp = tmp_path / f"{name}.json"
    sp.write_text(json.dumps(site_obj), encoding="utf-8")
    return sp, sv


def test_shipped_presets_are_clean_and_resolve_bpw(tmp_path: Path) -> None:
    reg = load_public_presets(DEFAULT_PUBLIC_PRESETS_PATH)
    assert len(reg.presets) == 2
    assert reg.match_tolerance_bpw == 0.05

    e_hi, p_hi = resolve_bpw_preset(4.2)
    assert e_hi.variant == "4.2bpw"
    assert e_hi.bpw == 4.2401
    assert p_hi.name == "4.2bpw.json"

    e_lo, p_lo = resolve_bpw_preset(3.3)
    assert e_lo.variant == "3.3bpw"
    assert e_lo.bpw == 3.303
    assert p_lo.name == "3.3bpw.json"

    with pytest.raises(ValueError, match="No measured preset matches"):
        resolve_bpw_preset(3.8)
    with pytest.raises(ValueError, match="positive finite"):
        resolve_bpw_preset(float("nan"))

    for fname in ("public_presets.json", "4.2bpw.json", "3.3bpw.json"):
        txt = (PRESETS_DIR / fname).read_text(encoding="utf-8")
        assert_clean_public_text(txt, context=fname)
        assert ("TM" + "PDIR") not in txt
        assert ("/" + "tmp") not in txt

    site_p, _ = _make_site(tmp_path)
    cfg_hi = load_config(p_hi, site=site_p)
    cfg_lo = load_config(p_lo, site=site_p)
    assert cfg_hi.experts.pair_grid == GRID_9PAIR_GU3TO5_DN4TO6
    assert cfg_hi.effective_allocation_pair_grid() == GRID_5PAIR_GU4TO5_DN4TO6
    assert cfg_lo.experts.pair_grid == GRID_9PAIR_GU2TO4_DN2TO4
    assert cfg_lo.effective_allocation_pair_grid() == GRID_9PAIR_GU2TO4_DN2TO4


def test_site_precedence_and_fail_closed_unresolved_vars(tmp_path: Path) -> None:
    site_env_p, _ = _make_site(tmp_path, "env_site")
    site_cli_p, cli_sv = _make_site(tmp_path, "cli_site")
    override_root = str(tmp_path / "cli_site" / "res" / "sub")

    with mock.patch.dict(os.environ, {SITE_ENV: str(site_env_p)}, clear=False):
        p_env = resolve_site_profile()
        assert p_env.name == "env_site"

        p_cli = resolve_site_profile(site=site_cli_p)
        assert p_cli.name == "cli_site"

        p_set = resolve_site_profile(site=site_cli_p, overrides=[f"research_root={override_root}"])
        assert p_set.vars_dict()["research_root"] == override_root
        assert p_set.vars_dict()["calib_root"] == cli_sv["calib_root"]

    raw = json.loads((PRESETS_DIR / "4.2bpw.json").read_text(encoding="utf-8"))
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop(SITE_ENV, None)
        with pytest.raises(ValueError, match="unresolved site variable"):
            parse_config(raw)


def test_tmp_root_rejection_without_forbidden_literals(tmp_path: Path) -> None:
    t_seg = "t" + "mp"
    for bad in (
        f"/{t_seg}",
        f"/{t_seg}/foo",
        f"/private/{t_seg}/bar",
        f"/var/{t_seg}/baz",
        "/dev/shm/x",
        tempfile.gettempdir(),
        str(Path(tempfile.gettempdir()) / "nested"),
    ):
        with pytest.raises(ValueError, match="forbidden tmp root"):
            check_not_tmp(bad)

    custom_tmp = tmp_path / "env_scratch_tmp"
    custom_tmp.mkdir()
    with (
        mock.patch.dict(os.environ, {"TM" + "PDIR": str(custom_tmp)}, clear=False),
        pytest.raises(ValueError, match="forbidden tmp root"),
    ):
        check_not_tmp(custom_tmp / "child")

    good = tmp_path / "safe_workspace"
    assert check_not_tmp(good) == good.resolve(strict=False)


def test_strict_write_path_lexical_symlink_walk_and_root_guards(tmp_path: Path) -> None:
    cand = (tmp_path / "cand").resolve()
    cand.mkdir()
    outside = (tmp_path / "outside").resolve()
    outside.mkdir()

    ok = check_write_path_strict(cand / "run1" / "file.json", candidate_root=cand)
    assert ok == cand / "run1" / "file.json"

    with pytest.raises(ValueError, match="strictly inside candidate_root"):
        check_write_path_strict(cand, candidate_root=cand)

    with pytest.raises(ValueError, match="strictly inside candidate_root"):
        check_write_path_strict(outside / "file.json", candidate_root=cand)

    link_dir = cand / "link_out"
    link_dir.symlink_to(outside)
    with pytest.raises(ValueError, match="symlink"):
        check_write_path_strict(link_dir / "file.json", candidate_root=cand)

    # Symlinked ancestor pointing to parent dir must be caught before canonical root stops walk.
    parent_link = cand / "loop_parent"
    parent_link.symlink_to(cand.parent)
    with pytest.raises(ValueError, match="symlink"):
        check_write_path_strict(parent_link / "cand" / "sub" / "f.json", candidate_root=cand)

    # Raw symlinked allowed_write_root must not bypass ancestor symlink detection.
    raw_link_root = tmp_path / "raw_link_root"
    raw_link_root.symlink_to(cand)
    with pytest.raises(ValueError, match="symlink"):
        check_write_path_strict(
            raw_link_root / "sub" / "f.json",
            allowed_write_roots=(raw_link_root,),
        )

    # Read / cache / lock root enforcement
    read_root = (tmp_path / "ro").resolve()
    read_root.mkdir()
    assert check_read_path(read_root / "a.json", (read_root,), "ro") == read_root / "a.json"
    with pytest.raises(ValueError, match="outside site allowed_read_roots"):
        check_read_path(outside / "a.json", (read_root,), "ro")

    cache_root = (tmp_path / "cache_ok").resolve()
    cache_root.mkdir()
    assert check_cache_write_path(cache_root / "triton", "cache", allowed_cache_roots=(cache_root,))
    with pytest.raises(ValueError, match="outside site allowed_cache_roots"):
        check_cache_write_path(outside / "triton", "cache", allowed_cache_roots=(cache_root,))

    lock_p = (tmp_path / "locks" / "q.lock").resolve()
    assert check_lock_write_path(lock_p, allowed_lock_paths=(lock_p,)) == lock_p
    with pytest.raises(ValueError, match="outside site allowed_lock_paths"):
        check_lock_write_path(tmp_path / "locks" / "other.lock", allowed_lock_paths=(lock_p,))


def test_cli_bpw_dry_run_stages_and_public_redaction(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    site_p, sv = _make_site(tmp_path)
    out_42 = Path(sv["candidate_root"]) / "run_42"
    out_33 = Path(sv["candidate_root"]) / "run_33"

    for bpw, exp_var, out_d in (("4.2", "4.2bpw", out_42), ("3.3", "3.3bpw", out_33)):
        rc = cli.main(
            ["run", "--bpw", bpw, "--site", str(site_p), "--out-dir", str(out_d), "--dry-run"]
        )
        assert rc == 0
        raw_out = capsys.readouterr().out
        assert find_forbidden_public_terms(raw_out) == []
        obj = json.loads(raw_out)
        assert obj["dry_run"] is True
        assert obj["variant"] == exp_var
        assert obj["inprocess_stages"] == ["experts", "dense"]
        assert "tier" not in obj
        assert "commands" not in obj

    # --stage experts --stop-after pass1
    rc = cli.main(
        [
            "run",
            "--bpw",
            "4.2",
            "--site",
            str(site_p),
            "--out-dir",
            str(out_42),
            "--stage",
            "experts",
            "--layers",
            "0,1",
            "--stop-after",
            "pass1",
            "--dry-run",
        ]
    )
    assert rc == 0
    obj_p1 = json.loads(capsys.readouterr().out)
    assert obj_p1["inprocess_experts"]["stop_after"] == "pass1"
    assert obj_p1["inprocess_experts"]["layers"] == [0, 1]

    # --stage export with internal-token redaction (long + short arm names)
    w3_dir = Path(sv["research_root"]) / "w3_exp"
    secret_long = "exp_secret_arm"
    out_red = Path(sv["candidate_root"]) / secret_long / "out"
    rc = cli.main(
        [
            "run",
            "--bpw",
            "4.2",
            "--site",
            str(site_p),
            "--stage",
            "export",
            "--experts-dir",
            str(w3_dir),
            "--out-dir",
            str(out_red),
            "--expert-variant",
            secret_long,
            "--dry-run",
        ]
    )
    assert rc == 0
    raw_ex = capsys.readouterr().out
    assert secret_long not in raw_ex
    ex_obj = json.loads(raw_ex)
    assert ex_obj["out_dir"] == "<redacted>"
    assert ex_obj["inprocess_export"]["variant"] == "4.2bpw"

    # Short 2-char arm override redacts only whole path components, not unrelated substrings.
    out_short_hit = Path(sv["candidate_root"]) / "ab" / "out"
    out_short_miss = Path(sv["candidate_root"]) / "cab_dir" / "out"
    for target, should_redact in ((out_short_hit, True), (out_short_miss, False)):
        rc = cli.main(
            [
                "run",
                "--bpw",
                "4.2",
                "--site",
                str(site_p),
                "--stage",
                "export",
                "--experts-dir",
                str(w3_dir),
                "--out-dir",
                str(target),
                "--expert-variant",
                "ab",
                "--dry-run",
            ]
        )
        assert rc == 0
        got = json.loads(capsys.readouterr().out)["out_dir"]
        assert (got == "<redacted>") is should_redact

    # Export job_dir inside out_dir must be rejected.
    with pytest.raises(ValueError, match="must not be equal to or inside out_dir"):
        cli.main(
            [
                "run",
                "--bpw",
                "4.2",
                "--site",
                str(site_p),
                "--stage",
                "export",
                "--experts-dir",
                str(w3_dir),
                "--out-dir",
                str(out_42),
                "--job-dir",
                str(out_42 / "nested_job"),
                "--dry-run",
            ]
        )

    # validate and plan subcommands work on shipped preset
    rc = cli.main(["validate", "--config", str(PRESETS_DIR / "4.2bpw.json"), "--site", str(site_p)])
    assert rc == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True

    rc = cli.main(
        [
            "plan",
            "--config",
            str(PRESETS_DIR / "3.3bpw.json"),
            "--site",
            str(site_p),
            "--layers",
            "0,1",
        ]
    )
    assert rc == 0
    pl = json.loads(capsys.readouterr().out)
    assert pl["pair_grid"] == GRID_9PAIR_GU2TO4_DN2TO4
    assert pl["selected_layers"] == [0, 1]
    assert "argv" not in pl


def test_no_private_script_or_module_refs_in_quant_comments_and_docstrings() -> None:
    """Comments and docstrings across quant/src and quant/tests carry no private script or module refs."""
    quant_root = Path(__file__).resolve().parents[1]
    q4_pfx = "q4_" + "35b_"
    s5_pfx = "s5_"
    banned_re = re.compile(
        "|".join(
            (
                re.escape(q4_pfx) + r"(?:wave\d|teacher|core|ple_compress)",
                re.escape(s5_pfx) + r"(?:w1_|q[34]_)",
                r"`(?:W1|W3|FQ|M|S|F3|Q5)\.[a-z_][a-z0-9_]*`",
            )
        ),
        re.IGNORECASE,
    )
    hits: list[str] = []
    for py_p in sorted(quant_root.rglob("*.py")):
        if "__pycache__" in py_p.parts:
            continue
        rel = py_p.relative_to(quant_root).as_posix()
        texts: list[tuple[int, str]] = []
        with py_p.open("rb") as fh:
            for tok in tokenize.tokenize(fh.readline):
                if tok.type == tokenize.COMMENT:
                    texts.append((tok.start[0], tok.string))
        tree = ast.parse(py_p.read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if (
                isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                and node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                texts.append((node.body[0].lineno, node.body[0].value.value))
        for ln, txt in texts:
            m = banned_re.search(txt)
            if m is not None:
                hits.append(f"{rel}:{ln}: {m.group(0)!r}")
    assert hits == [], f"private script/module refs found in comments/docstrings: {hits}"
