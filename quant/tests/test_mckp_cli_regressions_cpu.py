"""CPU regression tests for inline QE-01 and v2 preset CLI allocate / dry-run flows."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import sys
import types
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
from test_mckp_regressions_cpu import _make_site, _write_synthetic_costs_and_fisher

from erallm_quant import capture, cli, driver, seq, trellis
from erallm_quant.config import PRESETS_DIR, load_config
from erallm_quant.driver import experts_run as driver_experts_run


def test_inline_qe01_config_and_cli_allocate_synthetic(tmp_path: Path) -> None:
    """Inline QE-01 (single-layer robust + envelope and envelope='none') runs end-to-end via CLI allocate."""
    site, site_p = _make_site(tmp_path)
    cand_root = Path(site.vars_dict()["candidate_root"])
    research = Path(site.vars_dict()["research_root"])
    costs_dir = research / "synth_qe01_costs"
    fisher_p = research / "synth_fisher.json"
    _write_synthetic_costs_and_fisher(
        costs_dir, fisher_p, grid_name="grid_9pair_gu2to4_dn2to4", n_layers=4, n_exp=256, seed=31
    )

    raw = json.loads((PRESETS_DIR / "3.3bpw.json").read_text(encoding="utf-8"))
    raw["name"] = "inline_qe01_synth"
    raw["allocation"] = {
        "mode": "inline",
        "cost": {
            "cost_mode": "robust",
            "gamma": 0.35,
            "lam_rob": 1.0,
            "pen2": 2.0,
            "n_floor": 512.0,
        },
        "envelope": {
            "pool_u_range": [["grid_9pair_gu2to4_dn2to4", 2224, 2544, 32]],
            "units_run": 2384,
            "lam_ood": 0.25,
        },
    }
    cfg_p = tmp_path / "inline_qe01.json"
    cfg_p.write_text(json.dumps(raw, indent=2), encoding="utf-8")

    out_masked = cand_root / "qe01_masked"
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = cli.main(
            [
                "run",
                "--config",
                str(cfg_p),
                "--site",
                str(site_p),
                "--out-dir",
                str(out_masked),
                "--stage",
                "allocate",
                "--costs-dir",
                str(costs_dir),
                "--layers",
                "0,1",
            ]
        )
    assert rc == 0
    summary = json.loads(buf.getvalue())
    assert summary["stages"] == ["allocate"]
    plan = json.loads(Path(summary["alloc_plan_path"]).read_text(encoding="utf-8"))
    assert set(plan["layers"]) == {"L00", "L01"}
    for lk in ("L00", "L01"):
        rec = plan["layers"][lk]
        assert rec["target_units"] == 2384
        assert rec["n_groups"] <= 8
        assert sum(2 * kg + kd for kg, kd in rec["choices"]) == 2384
        assert rec["masked_entries"] > 0

    raw_unmasked = copy.deepcopy(raw)
    raw_unmasked["allocation"]["envelope"] = "none"
    um_cfg_p = tmp_path / "inline_qe01_unmasked.json"
    um_cfg_p.write_text(json.dumps(raw_unmasked, indent=2), encoding="utf-8")
    buf_um = io.StringIO()
    with redirect_stdout(buf_um):
        rc_um = cli.main(
            [
                "run",
                "--config",
                str(um_cfg_p),
                "--site",
                str(site_p),
                "--out-dir",
                str(cand_root / "qe01_unmasked"),
                "--stage",
                "allocate",
                "--costs-dir",
                str(costs_dir),
                "--layers",
                "0",
            ]
        )
    assert rc_um == 0
    um_plan = json.loads(
        Path(json.loads(buf_um.getvalue())["alloc_plan_path"]).read_text(encoding="utf-8")
    )
    assert um_plan["envelope"] == "none"
    assert um_plan["layers"]["L00"]["masked_entries"] == 0


def test_v2_presets_cli_allocate_and_dry_run_synthetic(tmp_path: Path) -> None:
    """Both shipped presets dry-run unmodified (40L) and run scaled cross-layer CLI allocate deterministically."""
    site, site_p = _make_site(tmp_path)
    cand_root = Path(site.vars_dict()["candidate_root"])
    research = Path(site.vars_dict()["research_root"])

    cases = (
        (
            "4.2bpw.json",
            "grid_9pair_gu3to5_dn4to6",
            "grid_5pair_gu4to5_dn4to6",
            16,
            40,
            192,
            196,
            [["grid_9pair_gu3to5_dn4to6", 160, 224, 8], ["grid_5pair_gu4to5_dn4to6", 192, 224, 8]],
            192,
            224,
            4,
        ),
        (
            "3.3bpw.json",
            "grid_9pair_gu2to4_dn2to4",
            "grid_9pair_gu2to4_dn2to4",
            16,
            40,
            148,
            148,
            [["grid_9pair_gu2to4_dn2to4", 140, 156, 4]],
            140,
            156,
            4,
        ),
    )
    for (
        preset_name,
        exp_grid,
        _alloc_grid,
        n_exp,
        n_layers,
        u_run,
        u_ref,
        pool_range,
        u_min,
        u_max,
        u_step,
    ) in cases:
        stem = preset_name[:-5]
        costs_dir = research / f"costs_{stem}"
        fisher_p = research / f"fisher_{stem}.json"
        _write_synthetic_costs_and_fisher(
            costs_dir, fisher_p, grid_name=exp_grid, n_layers=n_layers, n_exp=n_exp, seed=42
        )
        shipped_p = str(PRESETS_DIR / preset_name)
        out_dry = cand_root / f"dry_{stem}"

        # 1. Dry-run directly on unmodified shipped 40-layer preset.
        buf_dry = io.StringIO()
        with redirect_stdout(buf_dry):
            rc_dry = cli.main(
                [
                    "run",
                    "--config",
                    shipped_p,
                    "--site",
                    str(site_p),
                    "--out-dir",
                    str(out_dry),
                    "--stage",
                    "allocate",
                    "--costs-dir",
                    str(costs_dir),
                    "--fisher-summary-json",
                    str(fisher_p),
                    "--dry-run",
                ]
            )
        assert rc_dry == 0
        assert not out_dry.exists()
        dry_spec = json.loads(buf_dry.getvalue())
        assert dry_spec["stage"] == "allocate"
        assert dry_spec["inprocess_allocate"]["layers"] == list(range(40))
        assert dry_spec["inprocess_stages"] == ["allocate"]

        # 2. Live cross-layer allocate on 4L/16-expert scaled copy of the shipped preset (fast & deterministic).
        raw = json.loads((PRESETS_DIR / preset_name).read_text(encoding="utf-8"))
        raw["n_layers"] = n_layers
        raw["experts"]["units_per_layer"] = u_run
        raw["allocation"]["envelope"]["pool_u_range"] = pool_range
        raw["allocation"]["envelope"]["units_run"] = u_run
        raw["allocation"]["cross_layer"]["u_ref"] = u_ref
        raw["allocation"]["cross_layer"]["u_min"] = u_min
        raw["allocation"]["cross_layer"]["u_max"] = u_max
        raw["allocation"]["cross_layer"]["u_step"] = u_step
        raw["allocation"]["cross_layer"]["total_units"] = n_layers * u_ref
        scaled_p = tmp_path / f"scaled_{preset_name}"
        scaled_p.write_text(json.dumps(raw, indent=2), encoding="utf-8")

        out_r1 = cand_root / f"alloc_{stem}_r1"
        out_r2 = cand_root / f"alloc_{stem}_r2"
        for out_dir in (out_r1, out_r2):
            buf_run = io.StringIO()
            with redirect_stdout(buf_run):
                rc = cli.main(
                    [
                        "run",
                        "--config",
                        str(scaled_p),
                        "--site",
                        str(site_p),
                        "--out-dir",
                        str(out_dir),
                        "--stage",
                        "allocate",
                        "--costs-dir",
                        str(costs_dir),
                        "--fisher-summary-json",
                        str(fisher_p),
                    ]
                )
            assert rc == 0
            run_sum = json.loads(buf_run.getvalue())
            assert run_sum["n_layers"] == n_layers
            assert sum(run_sum["units_by_layer"]) == n_layers * u_ref
        plan1 = json.loads((out_r1 / "alloc_plan.json").read_text(encoding="utf-8"))
        plan2 = json.loads((out_r2 / "alloc_plan.json").read_text(encoding="utf-8"))
        assert plan1["total_units"] == n_layers * u_ref
        assert plan1["layers"] == plan2["layers"]
        assert plan1["cross_layer"]["units_by_layer"] == plan2["cross_layer"]["units_by_layer"]
        assert plan1["cross_layer"]["pool_misses"] == 0


def test_run_experts_full_layer_range_writes_canonical_summary_and_keeps_2l_subset(
    tmp_path: Path,
) -> None:
    """Explicit `--layers 0-39` normalizes sel_layers to None -> `quant_experts_summary.json`, keeping 2L subset intact."""
    site, site_p = _make_site(tmp_path)
    vars_d = site.vars_dict()
    cand_root = Path(vars_d["candidate_root"])
    research = Path(vars_d["research_root"])
    bf16_dir = research / "fake_bf16_40l"
    bf16_dir.mkdir(parents=True, exist_ok=True)
    (bf16_dir / "config.json").write_text(
        json.dumps(
            {
                "num_hidden_layers": 40,
                "hc_count": 1,
                "hidden_size": 16,
                "moe_intermediate_size": 16,
                "num_experts": 4,
                "ple_layer_ids": [],
            }
        ),
        encoding="utf-8",
    )
    infra_dir = research / "fake_infra"
    infra_dir.mkdir(parents=True, exist_ok=True)

    raw = json.loads((PRESETS_DIR / "3.3bpw.json").read_text(encoding="utf-8"))
    raw["name"] = "full_40l_summary_test"
    raw["bf16_dir"] = str(bf16_dir)
    raw["infra_dir"] = str(infra_dir)
    raw["device"] = "cpu"
    raw["experts"]["yaqa_fisher"] = False
    raw["experts"]["cs_svh"] = False
    raw["experts"]["fisher_dir"] = None
    cfg_p = tmp_path / "full_40l.json"
    cfg_p.write_text(json.dumps(raw, indent=2), encoding="utf-8")
    cfg = load_config(cfg_p, site=site_p)

    fake_torch = types.SimpleNamespace(
        device=lambda s: types.SimpleNamespace(type=str(s)),
        cuda=types.SimpleNamespace(is_available=lambda: False),
        backends=types.SimpleNamespace(
            cuda=types.SimpleNamespace(matmul=types.SimpleNamespace(allow_tf32=False)),
            cudnn=types.SimpleNamespace(allow_tf32=False),
        ),
        get_float32_matmul_precision=lambda: "highest",
        set_float32_matmul_precision=lambda _p: None,
    )
    cal_override = (
        np.zeros((1, 2), dtype=np.int64),
        {"d0": (0, 1)},
        {"total_seqs": 1, "domain_ordered_calib_digest": "0" * 16},
    )

    def _run_case(
        out_name: str, layers_arg: Any
    ) -> tuple[Path, dict[str, Any], dict[int, tuple[str, str]]]:
        fps: dict[int, tuple[str, str]] = {}

        def _fake_resume(
            l_idx: int,
            *,
            layer_resume_fp: str,
            strict_resume_fp: str,
            **_kw: Any,
        ) -> tuple[dict[str, Any], str]:
            fps[int(l_idx)] = (layer_resume_fp, strict_resume_fp)
            return (
                {
                    "used_units": 2384,
                    "n_groups": 1,
                    "opt_mckp_cost": 0.0,
                    "codes_sha256": "a" * 64,
                },
                "b" * 64,
            )

        out_dir = cand_root / out_name
        with (
            mock.patch.dict(sys.modules, {"torch": fake_torch}),
            mock.patch.object(trellis, "build_quants_w15_wave1", return_value={}),
            mock.patch.object(seq, "StqTorchDecodeCache", return_value=None),
            mock.patch.object(
                capture, "open_bf16_reader", return_value=contextlib.nullcontext(None)
            ),
            mock.patch.object(
                driver_experts_run,
                "_init_bf16_capture_state",
                return_value=(None, np.zeros((1, 2, 1, 16), dtype=np.uint16)),
            ),
            mock.patch.object(
                driver_experts_run, "_try_resume_expert_layer", side_effect=_fake_resume
            ),
            mock.patch.object(capture, "load_layer_to_device", return_value={"w_rtr": None}),
            mock.patch.object(
                capture, "propagate_layer_u16", side_effect=lambda _l, h, *_a, **_kw: h
            ),
        ):
            rep = driver.run_experts(
                cfg,
                out_dir=out_dir,
                layers=layers_arg,
                acquire_lock=False,
                calib_override=cal_override,
                validate_35b_geometry=False,
                viterbi_backend="oracle",
                run_cuda_gate0=False,
                stop_after="pass1",
            )
        return out_dir / "arms" / cfg.name, rep, fps

    arm_range, rep_range, fps_range = _run_case("full_range_str", "0-39")
    arm_list, rep_list, fps_list = _run_case("full_range_list", list(range(40)))
    arm_none, rep_none, fps_none = _run_case("full_none", None)
    arm_2l, rep_2l, fps_2l = _run_case("subset_2l", "0,1")

    for arm_d, rep in ((arm_range, rep_range), (arm_list, rep_list), (arm_none, rep_none)):
        summary_files = sorted(p.name for p in arm_d.glob("quant_experts_summary*.json"))
        assert summary_files == ["quant_experts_summary.json"]
        assert rep["selected_layers"] is None
        saved = json.loads((arm_d / "quant_experts_summary.json").read_text(encoding="utf-8"))
        assert saved["selected_layers"] is None

    assert fps_range == fps_none == fps_list
    assert sorted(p.name for p in arm_2l.glob("quant_experts_summary*.json")) == [
        "quant_experts_summary_L00_01.json"
    ]
    assert rep_2l["selected_layers"] == [0, 1]
    assert fps_2l[0] == fps_none[0] and fps_2l[1] == fps_none[1]
