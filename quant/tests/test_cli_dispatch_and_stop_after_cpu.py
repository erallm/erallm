"""CPU regression tests for CLI --stop-after pass1, deterministic dry-run, and stage dispatch."""

from __future__ import annotations

import fcntl
import io
import json
import os
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
from test_public_bpw_cli_cpu import _make_site

from erallm_quant import cli, config, driver
from erallm_quant.config import PRESETS_DIR, load_config
from erallm_quant.driver import env_lock as driver_env_lock


def test_cli_stop_after_pass1_dry_run_guards_and_dispatch(tmp_path: Path) -> None:
    """CLI --stop-after pass1 works with --layers 0,1 on presets, rejects non-experts, and forwards stop_after."""
    site, site_p = _make_site(tmp_path)
    cand_root = Path(site.vars_dict()["candidate_root"])

    for cfg_name in ("4.2bpw.json", "3.3bpw.json"):
        cfg_p = str(PRESETS_DIR / cfg_name)
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli.main(
                [
                    "run",
                    "--config",
                    cfg_p,
                    "--site",
                    str(site_p),
                    "--out-dir",
                    str(cand_root / f"p1_dry_{cfg_name[:-5]}"),
                    "--layers",
                    "0,1",
                    "--stop-after",
                    "pass1",
                    "--dry-run",
                ]
            )
        assert rc == 0
        spec = json.loads(buf.getvalue())
        assert spec["stage"] == "experts"
        assert spec["inprocess_experts"]["layers"] == [0, 1]
        assert spec["inprocess_experts"]["stop_after"] == "pass1"

        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            rc2 = cli.main(
                [
                    "run",
                    "--config",
                    cfg_p,
                    "--site",
                    str(site_p),
                    "--out-dir",
                    str(cand_root / f"p1_dry_all_{cfg_name[:-5]}"),
                    "--stop-after",
                    "pass1",
                    "--dry-run",
                ]
            )
        assert rc2 == 0
        spec2 = json.loads(buf2.getvalue())
        assert spec2["stage"] == "experts"
        assert spec2["inprocess_experts"]["stop_after"] == "pass1"

    buf_bpw = io.StringIO()
    with redirect_stdout(buf_bpw):
        rc_bpw = cli.main(
            [
                "run",
                "--bpw",
                "4.2",
                "--site",
                str(site_p),
                "--out-dir",
                str(cand_root / "p1_bpw"),
                "--layers",
                "0,1",
                "--stop-after",
                "pass1",
                "--dry-run",
            ]
        )
    assert rc_bpw == 0
    raw_bpw = buf_bpw.getvalue()
    assert config.find_forbidden_public_terms(raw_bpw) == []
    spec_bpw = json.loads(raw_bpw)
    assert spec_bpw["inprocess_experts"]["stop_after"] == "pass1"
    assert spec_bpw["variant"] == "4.2bpw"

    for bad_stage in ("all", "dense"):
        with pytest.raises(ValueError, match="--stop-after is only supported with --stage experts"):
            cli.main(
                [
                    "run",
                    "--config",
                    str(PRESETS_DIR / "4.2bpw.json"),
                    "--site",
                    str(site_p),
                    "--out-dir",
                    str(cand_root / f"p1_bad_{bad_stage}"),
                    "--stage",
                    bad_stage,
                    "--stop-after",
                    "pass1",
                    "--dry-run",
                ]
            )

    seen: list[dict[str, Any]] = []

    def _fake_p1(_c: Any, **kw: Any) -> dict[str, Any]:
        seen.append(dict(kw))
        return {
            "total_units": 122880,
            "backends": {"cuda_viterbi": 0},
            "stop_after": kw.get("stop_after"),
        }

    buf_run = io.StringIO()
    with mock.patch.object(driver, "run_experts", side_effect=_fake_p1), redirect_stdout(buf_run):
        rc_r = cli.main(
            [
                "run",
                "--config",
                str(PRESETS_DIR / "4.2bpw.json"),
                "--site",
                str(site_p),
                "--out-dir",
                str(cand_root / "p1_run"),
                "--layers",
                "0,1",
                "--stop-after",
                "pass1",
            ]
        )
    assert rc_r == 0
    assert len(seen) == 1
    assert seen[0]["stop_after"] == "pass1" and seen[0]["layers"] == "0,1"
    assert json.loads(buf_run.getvalue())["stop_after"] == "pass1"

    cfg_a = load_config(PRESETS_DIR / "4.2bpw.json", site=site)
    with pytest.raises(ValueError, match="unknown stop_after"):
        driver.run_experts(cfg_a, out_dir=cand_root / "bad_sa", stop_after="pass2")


def test_inproc_dry_run_deterministic_and_stage_dispatch(tmp_path: Path) -> None:
    """In-process dry-run is byte-deterministic across presets/stages; live --stage all shares one site lock."""
    site, site_p = _make_site(tmp_path)
    cand_root = Path(site.vars_dict()["candidate_root"])
    lock_file = Path(site.vars_dict()["lock_path"])
    research = Path(site.vars_dict()["research_root"])
    w3_p = research / "w3_exp"
    w3_p.mkdir(parents=True, exist_ok=True)

    repack_raw = json.loads((PRESETS_DIR / "3.3bpw.json").read_text(encoding="utf-8"))
    repack_raw["name"] = "repack_case"
    repack_raw["allocation"] = {
        "mode": "repack",
        "source": str(research / "pool_src"),
        "pool_mask": True,
        "cost": {"cost_mode": "robust", "gamma": 0.35, "lam_rob": 1.0, "pen2": 2.0},
    }
    (research / "pool_src").mkdir(parents=True, exist_ok=True)
    repack_p = tmp_path / "repack_case.json"
    repack_p.write_text(json.dumps(repack_raw, indent=2), encoding="utf-8")

    cases = (
        (PRESETS_DIR / "4.2bpw.json", "experts", ["experts"], ("inprocess_experts",)),
        (PRESETS_DIR / "4.2bpw.json", "dense", ["dense"], ("inprocess_dense",)),
        (
            PRESETS_DIR / "4.2bpw.json",
            "all",
            ["experts", "dense"],
            ("inprocess_experts", "inprocess_dense"),
        ),
        (PRESETS_DIR / "3.3bpw.json", "experts", ["experts"], ("inprocess_experts",)),
        (PRESETS_DIR / "3.3bpw.json", "dense", ["dense"], ("inprocess_dense",)),
        (
            PRESETS_DIR / "3.3bpw.json",
            "all",
            ["experts", "dense"],
            ("inprocess_experts", "inprocess_dense"),
        ),
        (repack_p, "allocate", ["allocate"], ("inprocess_repack",)),
        (repack_p, "dense", ["dense"], ("inprocess_dense",)),
        (repack_p, "all", ["allocate", "dense"], ("inprocess_repack", "inprocess_dense")),
    )
    for cfg_p, stage, exp_stages, req_keys in cases:
        out_dry = cand_root / f"det_{cfg_p.stem}_{stage}"
        argv = [
            "run",
            "--config",
            str(cfg_p),
            "--site",
            str(site_p),
            "--out-dir",
            str(out_dry),
            "--stage",
            stage,
            "--dry-run",
        ]
        b1, b2 = io.StringIO(), io.StringIO()
        with redirect_stdout(b1):
            rc1 = cli.main(argv)
        with redirect_stdout(b2):
            rc2 = cli.main(argv)
        assert rc1 == 0 and rc2 == 0
        assert b1.getvalue() == b2.getvalue()
        spec = json.loads(b1.getvalue())
        assert spec["inprocess_stages"] == exp_stages
        for rk in req_keys:
            assert rk in spec
        assert not out_dry.exists()

    with pytest.raises(ValueError, match=r"allocation\.mode='repack'"):
        cli.main(
            [
                "run",
                "--config",
                str(repack_p),
                "--site",
                str(site_p),
                "--out-dir",
                str(cand_root / "err_repack"),
                "--stage",
                "experts",
                "--dry-run",
            ]
        )

    ex_argv = [
        "run",
        "--config",
        str(PRESETS_DIR / "4.2bpw.json"),
        "--site",
        str(site_p),
        "--out-dir",
        str(cand_root / "exp_dry"),
        "--stage",
        "export",
        "--experts-dir",
        str(w3_p),
        "--dry-run",
    ]
    eb1, eb2 = io.StringIO(), io.StringIO()
    with redirect_stdout(eb1):
        assert cli.main(ex_argv) == 0
    with redirect_stdout(eb2):
        assert cli.main(ex_argv) == 0
    assert eb1.getvalue() == eb2.getvalue()
    assert json.loads(eb1.getvalue())["inprocess_stages"] == ["export"]

    # Contended site flock yields EXIT_LOCK_BUSY (75) across stage-b, all, allocate(repack), export.
    holder_fd = os.open(str(lock_file), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(holder_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for busy_argv in (
            [
                "run",
                "--config",
                str(PRESETS_DIR / "3.3bpw.json"),
                "--site",
                str(site_p),
                "--out-dir",
                str(cand_root / "busy_sb"),
                "--stage",
                "dense",
            ],
            [
                "run",
                "--config",
                str(PRESETS_DIR / "3.3bpw.json"),
                "--site",
                str(site_p),
                "--out-dir",
                str(cand_root / "busy_all"),
                "--stage",
                "all",
            ],
            [
                "run",
                "--config",
                str(repack_p),
                "--site",
                str(site_p),
                "--out-dir",
                str(cand_root / "busy_rep"),
                "--stage",
                "allocate",
            ],
            [
                "run",
                "--config",
                str(PRESETS_DIR / "4.2bpw.json"),
                "--site",
                str(site_p),
                "--out-dir",
                str(cand_root / "busy_exp"),
                "--stage",
                "export",
                "--experts-dir",
                str(w3_p),
            ],
        ):
            with redirect_stderr(io.StringIO()):
                assert cli.main(busy_argv) == driver.EXIT_LOCK_BUSY
    finally:
        fcntl.flock(holder_fd, fcntl.LOCK_UN)
        os.close(holder_fd)

    # Live --stage all holds ONE site lock across experts + stage-b and passes acquire_lock=False to both.
    call_log: list[tuple[str, bool]] = []
    cfg_b = load_config(PRESETS_DIR / "3.3bpw.json", site=site)

    def _fake_exp(c: Any, **kw: Any) -> dict[str, Any]:
        with pytest.raises(driver.LockBusyError), driver.acquire_site_lock(c):
            pass
        call_log.append(("experts", bool(kw.get("acquire_lock"))))
        return {"total_units": 100, "backends": {"cuda_viterbi": 1}}

    def _fake_sb(c: Any, **kw: Any) -> dict[str, Any]:
        with pytest.raises(driver.LockBusyError), driver.acquire_site_lock(c):
            pass
        call_log.append(("dense", bool(kw.get("acquire_lock"))))
        return {"stage": "B", "backends": {"cuda_viterbi": 2}}

    buf_all = io.StringIO()
    with (
        mock.patch.object(driver_env_lock, "query_gpu_vram_used_mib", return_value=128.0),
        mock.patch.object(driver, "run_experts", side_effect=_fake_exp),
        mock.patch.object(driver, "run_stage_b", side_effect=_fake_sb),
        redirect_stdout(buf_all),
    ):
        rc_all = cli.main(
            [
                "run",
                "--config",
                str(PRESETS_DIR / "3.3bpw.json"),
                "--site",
                str(site_p),
                "--out-dir",
                str(cand_root / "live_all"),
                "--stage",
                "all",
            ]
        )
    assert rc_all == 0
    assert call_log == [("experts", False), ("dense", False)]
    all_out = json.loads(buf_all.getvalue())
    assert all_out["stages"] == ["experts", "dense"]
    assert all_out["backends"] == {"cuda_viterbi": 3}
    with (
        mock.patch.object(driver_env_lock, "query_gpu_vram_used_mib", return_value=128.0),
        driver.acquire_site_lock(cfg_b),
    ):
        pass
