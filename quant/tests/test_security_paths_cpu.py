"""CPU security regression tests for lexical symlink walks, write-root guards, and atomic JSON IO."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pytest

from erallm_quant import cli, cli_alloc, config, driver, export
from erallm_quant.config import PRESETS_DIR, SiteProfile, load_config
from erallm_quant.driver import experts_run, repack, stage_b_export


def _make_site(scratch: Path) -> tuple[SiteProfile, Path]:
    cand = scratch / "cand_root"
    cache = scratch / "cache_root"
    research = scratch / "research"
    calib_dir = scratch / "calib"
    lock_p = scratch / "locks" / "gpu.lock"
    for d in (cand, cache, research, calib_dir, lock_p.parent):
        d.mkdir(parents=True, exist_ok=True)
    site_obj = {
        "schema_version": 1,
        "name": "sec_paths_site",
        "vars": {
            "research_root": str(research),
            "calib_root": str(calib_dir),
            "cache_root": str(cache),
            "candidate_root": str(cand),
            "lock_path": str(lock_p),
        },
        "allowed_read_roots": [str(research), str(calib_dir)],
        "allowed_write_roots": [str(cand)],
        "allowed_cache_roots": [str(cache)],
        "allowed_lock_paths": [str(lock_p)],
        "forbidden_write_roots": [str(research), str(calib_dir)],
    }
    site_p = scratch / "site.json"
    site_p.write_text(json.dumps(site_obj, indent=2), encoding="utf-8")
    prof = SiteProfile(
        name=site_obj["name"],
        vars=tuple(sorted(site_obj["vars"].items())),
        allowed_read_roots=tuple(site_obj["allowed_read_roots"]),
        allowed_write_roots=tuple(site_obj["allowed_write_roots"]),
        allowed_cache_roots=tuple(site_obj["allowed_cache_roots"]),
        allowed_lock_paths=tuple(site_obj["allowed_lock_paths"]),
        forbidden_write_roots=tuple(site_obj["forbidden_write_roots"]),
    )
    return prof, site_p


def _make_repack_cfg(scratch: Path, site: SiteProfile) -> Path:
    research = Path(site.vars_dict()["research_root"])
    src_arm = research / "repack_src"
    src_arm.mkdir(parents=True, exist_ok=True)
    raw = json.loads((PRESETS_DIR / "3.3bpw.json").read_text(encoding="utf-8"))
    raw["name"] = "repack_unit"
    raw["allocation"] = {
        "mode": "repack",
        "source": str(src_arm),
        "pool_mask": True,
        "cost": {"cost_mode": "robust", "gamma": 0.35, "lam_rob": 1.0, "pen2": 2.0},
    }
    p = scratch / "repack_cfg.json"
    p.write_text(json.dumps(raw, indent=2), encoding="utf-8")
    return p


def test_driver_write_helpers_reject_symlinked_subdirs_and_enforce_roots(tmp_path: Path) -> None:
    """Final write helpers reject symlinked parent dirs and forbidden/out-of-root targets."""
    cand_root = tmp_path / "cand_root"
    outside = tmp_path / "outside_target"
    forbidden = tmp_path / "forbidden_target"
    arm_dir = cand_root / "run1" / "arms" / "armA"
    for d in (cand_root, outside, forbidden, arm_dir):
        d.mkdir(parents=True, exist_ok=True)

    (arm_dir / "codes").symlink_to(outside)
    (arm_dir / "marks").symlink_to(forbidden)
    (arm_dir / "mckp_costs").symlink_to(outside)

    with pytest.raises(ValueError):
        driver._atomic_write_json(
            arm_dir / "marks" / "done_L00.json",
            {"ok": True},
            candidate_root=cand_root,
            allowed_write_roots=(cand_root,),
            forbidden_roots=(forbidden,),
        )
    assert not (forbidden / "done_L00.json").exists()

    with pytest.raises(ValueError):
        driver._atomic_savez(
            arm_dir / "mckp_costs" / "mckp_costs_L00.npz",
            candidate_root=cand_root,
            allowed_write_roots=(cand_root,),
            forbidden_roots=(forbidden,),
            x=np.zeros((2,), dtype=np.float64),
        )
    assert not (outside / "mckp_costs_L00.npz").exists()

    inner_real = cand_root / "inner_real"
    inner_real.mkdir(parents=True, exist_ok=True)
    sym_inner = arm_dir / "inner_sym"
    sym_inner.symlink_to(inner_real)
    with pytest.raises(ValueError, match="symlink"):
        driver._atomic_write_json(
            sym_inner / "test.json",
            {"ok": True},
            candidate_root=cand_root,
            allowed_write_roots=(cand_root,),
            forbidden_roots=(forbidden,),
        )
    assert not (inner_real / "test.json").exists()

    with pytest.raises(ValueError):
        export.atomic_write_json(
            arm_dir / "codes" / "escape.json",
            {"ok": True},
            allowed_write_roots=(cand_root,),
            forbidden_roots=(forbidden,),
        )
    assert not (outside / "escape.json").exists()
    with pytest.raises(ValueError, match="symlink"):
        export.atomic_write_json(
            sym_inner / "escape2.json",
            {"ok": True},
            allowed_write_roots=(cand_root,),
        )
    assert not (inner_real / "escape2.json").exists()


def test_check_write_path_strict_rejects_symlink_ancestors_before_resolve(tmp_path: Path) -> None:
    """check_write_path_strict rejects symlinks on path and every parent before resolve."""
    cand = tmp_path / "cand_root"
    real_sub = cand / "real_sub"
    real_sub.mkdir(parents=True, exist_ok=True)

    evil_sym = tmp_path / "evil_sym_to_cand"
    evil_sym.symlink_to(cand)
    with pytest.raises(ValueError, match="symlink"):
        config.check_write_path_strict(
            evil_sym / "nested" / "stage_b",
            allowed_write_roots=(cand,),
            field_name="stage_b",
        )

    sym_job = cand / "sym_job"
    sym_job.symlink_to(real_sub)
    with pytest.raises(ValueError, match="symlink"):
        config.check_write_path_strict(
            sym_job / "deep" / "stage_b",
            allowed_write_roots=(cand,),
            field_name="stage_b",
        )

    sym_leaf = cand / "sym_leaf"
    sym_leaf.symlink_to(real_sub)
    with pytest.raises(ValueError, match="symlink"):
        config.check_write_path_strict(
            sym_leaf,
            allowed_write_roots=(cand,),
            field_name="stage_b",
        )

    with pytest.raises(ValueError, match="symlink"):
        config.check_write_path_strict(
            sym_job / "a" / "b" / "c" / "stage_b",
            allowed_write_roots=(),
            field_name="stage_b",
        )

    ok = config.check_write_path_strict(
        real_sub / "ok_job" / "stage_b",
        allowed_write_roots=(cand,),
        field_name="stage_b",
    )
    assert ok == (real_sub / "ok_job" / "stage_b").resolve(strict=False)


def test_cli_inproc_rejects_symlinked_out_dir_and_parents(tmp_path: Path) -> None:
    """Every in-process CLI stage rejects symlinked --out-dir, parent dirs, and --job-dir."""
    site, site_p = _make_site(tmp_path)
    cand = Path(site.vars_dict()["candidate_root"])
    research = Path(site.vars_dict()["research_root"])
    real_inner = cand / "real_target"
    real_inner.mkdir(parents=True, exist_ok=True)

    sym_out = cand / "sym_out"
    sym_out.symlink_to(real_inner)
    sym_parent = cand / "sym_parent"
    sym_parent.symlink_to(real_inner)
    nested_under_sym_parent = sym_parent / "child_out"
    sym_job = cand / "sym_job"
    sym_job.symlink_to(real_inner)

    w3_p = research / "w3_exp"
    costs_p = research / "costs_dir"
    w3_p.mkdir(parents=True, exist_ok=True)
    costs_p.mkdir(parents=True, exist_ok=True)
    repack_cfg_p = _make_repack_cfg(tmp_path, site)

    def _forbid_exec(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("symlink bypass reached driver lock/execution")

    entries: list[tuple[str, list[str]]] = [
        (
            "experts",
            [
                "run",
                "--config",
                str(PRESETS_DIR / "3.3bpw.json"),
                "--site",
                str(site_p),
                "--stage",
                "experts",
            ],
        ),
        (
            "dense",
            [
                "run",
                "--config",
                str(PRESETS_DIR / "3.3bpw.json"),
                "--site",
                str(site_p),
                "--stage",
                "dense",
            ],
        ),
        (
            "export",
            [
                "run",
                "--config",
                str(PRESETS_DIR / "4.2bpw.json"),
                "--site",
                str(site_p),
                "--stage",
                "export",
                "--experts-dir",
                str(w3_p),
            ],
        ),
        (
            "repack",
            ["run", "--config", str(repack_cfg_p), "--site", str(site_p), "--stage", "allocate"],
        ),
        (
            "all",
            [
                "run",
                "--config",
                str(PRESETS_DIR / "3.3bpw.json"),
                "--site",
                str(site_p),
                "--stage",
                "all",
            ],
        ),
        (
            "inline-allocate",
            [
                "run",
                "--config",
                str(PRESETS_DIR / "3.3bpw.json"),
                "--site",
                str(site_p),
                "--stage",
                "allocate",
                "--costs-dir",
                str(costs_p),
            ],
        ),
    ]

    with (
        mock.patch.object(driver, "acquire_site_lock", side_effect=_forbid_exec),
        mock.patch.object(experts_run, "acquire_site_lock", side_effect=_forbid_exec),
        mock.patch.object(stage_b_export, "acquire_site_lock", side_effect=_forbid_exec),
        mock.patch.object(repack, "acquire_site_lock", side_effect=_forbid_exec),
    ):
        for _label, base_argv in entries:
            for bad_out in (sym_out, nested_under_sym_parent):
                for dry_flag in ([], ["--dry-run"]):
                    with pytest.raises(ValueError, match="symlink"):
                        cli.main([*base_argv, "--out-dir", str(bad_out), *dry_flag])

        for label, base_argv in entries:
            if label not in ("dense", "export", "all"):
                continue
            with pytest.raises(ValueError, match="symlink"):
                cli.main(
                    [
                        *base_argv,
                        "--out-dir",
                        str(cand / f"clean_{label}"),
                        "--job-dir",
                        str(sym_job),
                    ]
                )

    # Defense-in-depth: even if build_launch_spec dereferenced paths, drivers still receive raw unresolved out_dir.
    orig_bls = cli.build_launch_spec

    def _fake_deref_spec(cfg: Any, stage: str, **kw: Any) -> dict[str, Any]:
        clean_kw = dict(kw)
        clean_kw["out_dir"] = real_inner
        if clean_kw.get("job_dir") is not None:
            clean_kw["job_dir"] = real_inner / "job_sub"
        return orig_bls(cfg, stage, **clean_kw)

    with (
        mock.patch.object(cli, "build_launch_spec", side_effect=_fake_deref_spec),
        mock.patch.object(driver, "acquire_site_lock", side_effect=_forbid_exec),
        mock.patch.object(experts_run, "acquire_site_lock", side_effect=_forbid_exec),
        mock.patch.object(stage_b_export, "acquire_site_lock", side_effect=_forbid_exec),
        mock.patch.object(repack, "acquire_site_lock", side_effect=_forbid_exec),
    ):
        for label, base_argv in entries:
            if label in ("all", "inline-allocate"):
                continue
            with pytest.raises(ValueError, match="symlink"):
                cli.main([*base_argv, "--out-dir", str(sym_out)])

    with pytest.raises(ValueError, match="symlink"):
        config.check_write_path_strict(
            sym_parent / ".." / "escape_sibling",
            candidate_root=cand,
            allowed_write_roots=(cand,),
            field_name="out_dir",
        )
    assert list(real_inner.iterdir()) == []


def test_export_default_job_dir_is_sibling_with_symlink_and_root_checks(tmp_path: Path) -> None:
    """Default export job dir is sibling `.<out_name>._export_job` inside the write root with symlink checks."""
    site, _site_p = _make_site(tmp_path)
    cand = Path(site.vars_dict()["candidate_root"])
    research = Path(site.vars_dict()["research_root"])
    cfg = load_config(PRESETS_DIR / "4.2bpw.json", site=site)
    w3_p = research / "w3_exp"
    w3_p.mkdir(parents=True, exist_ok=True)

    target_out = cand / "first_export_ckpt"
    expected_job = (cand / ".first_export_ckpt._export_job").resolve(strict=False)

    spec = cli.build_launch_spec(cfg, "export", out_dir=target_out, experts_dir=w3_p)
    job_inproc = Path(spec["inprocess_export"]["job_dir"])
    out_inproc = Path(spec["inprocess_export"]["out_dir"])
    assert job_inproc == expected_job
    assert not job_inproc.is_relative_to(out_inproc)
    assert job_inproc.is_relative_to(cand.resolve(strict=False))

    real_sub = cand / "real_sub"
    real_sub.mkdir(parents=True, exist_ok=True)
    sym_sibling = cand / ".sym_sib_ckpt._export_job"
    sym_sibling.symlink_to(real_sub)
    with pytest.raises(ValueError, match="symlink"):
        cli.build_launch_spec(cfg, "export", out_dir=cand / "sym_sib_ckpt", experts_dir=w3_p)
    with pytest.raises(ValueError, match="symlink"):
        driver.run_export(cfg, wave3_experts_dir=w3_p, out_dir=cand / "sym_sib_ckpt", job_dir=None)


def test_symlink_to_parent_before_canonical_root_is_rejected(tmp_path: Path) -> None:
    """Lexical symlink walk rejects `link/agents/out` and `link/agents/../agents/out` loops."""
    base = tmp_path / "base"
    agents = base / "agents"
    agents.mkdir(parents=True, exist_ok=True)
    link = agents / "link"
    link.symlink_to(base, target_is_directory=True)
    for bad in (link / "agents" / "out", link / "agents" / ".." / "agents" / "out"):
        assert bad.resolve(strict=False) == (agents / "out").resolve(strict=False)
        with pytest.raises(ValueError, match="symlink"):
            config.check_write_path_strict(
                bad, candidate_root=agents, allowed_write_roots=(agents,)
            )
        with pytest.raises(ValueError, match="symlink"):
            config.check_write_dest(bad, agents, allowed_write_roots=(agents,))
    ok = config.check_write_path_strict(
        agents / "out", candidate_root=agents, allowed_write_roots=(agents,)
    )
    assert ok == (agents / "out").resolve(strict=False)


def test_export_job_dir_inside_out_dir_rejected(tmp_path: Path) -> None:
    """Export rejects job_dir equal to or nested inside out_dir in both CLI spec and driver."""
    site, _site_p = _make_site(tmp_path)
    cand = Path(site.vars_dict()["candidate_root"])
    research = Path(site.vars_dict()["research_root"])
    cfg = load_config(PRESETS_DIR / "4.2bpw.json", site=site)
    w3_p = research / "w3_exp"
    w3_p.mkdir(parents=True, exist_ok=True)
    out_p = cand / "ckpt_out"

    for bad_job in (out_p, out_p / "job"):
        with pytest.raises(ValueError, match="must not be equal to or inside out_dir"):
            cli.build_launch_spec(cfg, "export", out_dir=out_p, experts_dir=w3_p, job_dir=bad_job)
        with pytest.raises(ValueError, match="must not be equal to or inside out_dir"):
            driver.run_export(cfg, wave3_experts_dir=w3_p, out_dir=out_p, job_dir=bad_job)

    spec = cli.build_launch_spec(
        cfg, "export", out_dir=out_p, experts_dir=w3_p, job_dir=cand / "sibling_job"
    )
    assert "fingerprint" in spec


def test_raw_allowed_root_with_symlinked_ancestor_does_not_stop_walk(tmp_path: Path) -> None:
    """Passing a raw allowed_write_root containing a symlink does not stop the lexical symlink walk."""
    base = tmp_path / "base5"
    agents = base / "agents"
    agents.mkdir(parents=True, exist_ok=True)
    link = agents / "link"
    link.symlink_to(base, target_is_directory=True)
    raw_root = link / "agents"
    for bad in (raw_root / "out", raw_root / ".." / "agents" / "out"):
        with pytest.raises(ValueError, match="symlink"):
            config.check_write_path_strict(
                bad, candidate_root=agents, allowed_write_roots=(raw_root,)
            )
        with pytest.raises(ValueError, match="symlink"):
            config.check_write_dest(bad, agents, allowed_write_roots=(raw_root,))
    ok = config.check_write_path_strict(
        agents / "out", candidate_root=agents, allowed_write_roots=(raw_root,)
    )
    assert ok == (agents / "out").resolve(strict=False)


def test_cli_alloc_atomic_write_json_uses_exclusive_temp_and_ignores_symlink(
    tmp_path: Path,
) -> None:
    """cli_alloc._atomic_write_json creates an exclusive temp file via mkstemp and ignores predictable symlinks."""
    out_dir = tmp_path / "atomic_test"
    out_dir.mkdir(parents=True, exist_ok=True)
    victim = tmp_path / "victim.txt"
    victim.write_text("DO NOT OVERWRITE", encoding="utf-8")
    target = out_dir / "alloc_plan.json"
    predictable_tmp = target.with_name(f".{target.name}.pid{os.getpid()}.part")
    predictable_tmp.symlink_to(victim)

    mkstemp_calls: list[dict[str, Any]] = []
    orig_mkstemp = tempfile.mkstemp

    def _spy_mkstemp(*args: Any, **kwargs: Any) -> tuple[int, str]:
        mkstemp_calls.append({"args": args, "kwargs": dict(kwargs)})
        return orig_mkstemp(*args, **kwargs)

    with mock.patch.object(tempfile, "mkstemp", side_effect=_spy_mkstemp):
        cli_alloc._atomic_write_json(target, {"ok": True, "count": 42})

    assert victim.read_text(encoding="utf-8") == "DO NOT OVERWRITE"
    assert target.is_file() and not target.is_symlink()
    assert json.loads(target.read_text(encoding="utf-8")) == {"ok": True, "count": 42}
    assert len(mkstemp_calls) == 1
    assert Path(str(mkstemp_calls[0]["kwargs"].get("dir"))).resolve() == out_dir.resolve()

    victim2 = tmp_path / "victim2.txt"
    victim2.write_text("KEEP ME", encoding="utf-8")
    target2 = out_dir / "plan2.json"
    target2.symlink_to(victim2)
    cli_alloc._atomic_write_json(target2, {"replaced": True})
    assert victim2.read_text(encoding="utf-8") == "KEEP ME"
    assert not target2.is_symlink()
    assert json.loads(target2.read_text(encoding="utf-8")) == {"replaced": True}


def test_cache_and_lock_write_paths_reject_symlink_ancestors_before_root(tmp_path: Path) -> None:
    """Cache and lock path guards run a lexical symlink walk on raw paths before resolving."""
    site, _site_p = _make_site(tmp_path)
    vars_d = site.vars_dict()
    cand_root = Path(vars_d["candidate_root"])
    cache_root = Path(vars_d["cache_root"])
    lock_file = Path(vars_d["lock_path"])
    locks_dir = lock_file.parent
    other_dir = tmp_path / "other_target"
    other_dir.mkdir(parents=True, exist_ok=True)

    sym_to_parent = tmp_path / "sym_to_parent"
    sym_to_parent.symlink_to(tmp_path)
    sym_to_cache = tmp_path / "sym_to_cache"
    sym_to_cache.symlink_to(cache_root)
    sym_inside_cache = cache_root / "sym_inside"
    sym_inside_cache.symlink_to(other_dir)
    sym_locks = tmp_path / "sym_locks"
    sym_locks.symlink_to(locks_dir)
    sym_lock_file = locks_dir / "sym_gpu.lock"
    sym_lock_file.symlink_to(lock_file)

    for bad_cache in (
        sym_to_parent / "cache_root" / "triton",
        sym_to_cache / "triton",
        sym_to_cache,
        sym_inside_cache / "triton",
    ):
        with pytest.raises(ValueError, match="symlink"):
            config.check_cache_write_path(
                bad_cache,
                "TRITON_CACHE_DIR",
                allowed_cache_roots=(cache_root,),
            )

    assert (
        config.check_cache_write_path(
            cache_root / "triton",
            "TRITON_CACHE_DIR",
            allowed_cache_roots=(cache_root,),
        )
        == (cache_root / "triton").resolve()
    )

    for bad_lock in (
        sym_to_parent / "locks" / "gpu.lock",
        sym_locks / "gpu.lock",
        sym_lock_file,
    ):
        with pytest.raises(ValueError, match="symlink"):
            config.check_lock_write_path(
                bad_lock,
                "launch.lock_path",
                allowed_lock_paths=(lock_file,),
            )

    with pytest.raises(ValueError, match="symlink"):
        config.check_lock_write_path(
            sym_to_parent / "cand_root" / "gpu.lock",
            "launch.lock_path",
            allowed_write_roots=(cand_root,),
        )

    assert (
        config.check_lock_write_path(
            lock_file,
            "launch.lock_path",
            allowed_lock_paths=(lock_file,),
        )
        == lock_file.resolve()
    )

    cfg_base = load_config(PRESETS_DIR / "3.3bpw.json", site=site)
    for bad_lock_raw in (str(sym_locks / "gpu.lock"), str(sym_to_parent / "locks" / "gpu.lock")):
        bad_launch = object.__new__(type(cfg_base.launch))
        bad_launch.__dict__.update(cfg_base.launch.__dict__)
        bad_launch.__dict__["lock_path"] = bad_lock_raw
        bad_cfg = object.__new__(type(cfg_base))
        bad_cfg.__dict__.update(cfg_base.__dict__)
        bad_cfg.__dict__["launch"] = bad_launch
        with pytest.raises(ValueError, match="symlink"), driver.acquire_site_lock(bad_cfg):
            pass
