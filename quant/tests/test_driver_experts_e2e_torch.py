"""End-to-end 2-layer CPU torch tests for v2 presets (2-pass determinism + pass2 code identity) and inline QE-01/QE-02b."""

from __future__ import annotations

import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pytest
from _synth_experts_world import (
    build_experts_2layer_world,
    build_fast_w15_quants,
    compare_npz_members_bitwise,
    make_experts_recipe,
    write_scaled_v2_preset,
)

from erallm_quant import calib, capture, cli, config, driver, experts, mckp, trellis
from erallm_quant._deps import require_torch
from erallm_quant.driver import env_lock as driver_env_lock

pytestmark = pytest.mark.torch


def _unpack_codes_per_expert(codes_npz: Path) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    with np.load(codes_npz, allow_pickle=False) as cz:
        ng = int(cz["n_groups"])
        for gi in range(ng):
            exs = np.asarray(cz[f"g{gi}__experts"], dtype=np.int64).tolist()
            k_gu = int(cz[f"g{gi}__k_gu"])
            k_d = int(cz[f"g{gi}__k_d"])
            for pos, e_idx in enumerate(exs):
                rec: dict[str, Any] = {"k_gu": k_gu, "k_d": k_d}
                for nm in ("g", "u", "d"):
                    for part in ("words", "suh", "svh"):
                        rec[f"{nm}_{part}"] = np.asarray(cz[f"g{gi}__{nm}_{part}"][pos]).tobytes()
                out[int(e_idx)] = rec
    return out


def test_e2e_2layer_inproc_v2_configs_envelope_determinism_and_pass2_code_identity(
    tmp_path: Path,
) -> None:
    """E2E synthetic 2L CLI runs of 4.2bpw.json and 3.3bpw.json: determinism, envelope, pass-2 code identity."""
    world = build_experts_2layer_world(tmp_path, seed=20261501)
    cal_ret = (world["seqs"], world["offs"], world["cal_audit"])

    cases = (
        (
            "4.2bpw.json",
            "synth_4p2_v2",
            96,
            [["grid_9pair_gu3to5_dn4to6", 80, 112, 1], ["grid_5pair_gu4to5_dn4to6", 96, 112, 1]],
            98,
            1,
            "grid_9pair_gu3to5_dn4to6",
            "grid_5pair_gu4to5_dn4to6",
            True,
        ),
        (
            "3.3bpw.json",
            "synth_3p3_v2",
            74,
            [["grid_9pair_gu2to4_dn2to4", 70, 80, 1]],
            74,
            1,
            "grid_9pair_gu2to4_dn2to4",
            "grid_9pair_gu2to4_dn2to4",
            False,
        ),
    )

    orig_quant = experts.quantize_layer_experts_wave3

    for (
        preset_name,
        arm_name,
        p1_units,
        pool_u_range,
        u_ref,
        u_step,
        exp_p1_grid,
        exp_alloc_grid,
        exp_seq_q,
    ) in cases:
        cfg_p, site_p, cand_root = write_scaled_v2_preset(
            preset_name,
            world,
            tmp_path,
            name=arm_name,
            units_per_layer=p1_units,
            pool_u_range=pool_u_range,
            u_ref=u_ref,
            u_step=u_step,
        )
        cfg = config.load_config(cfg_p, site=site_p)
        assert cfg.experts.pair_grid == exp_p1_grid
        assert cfg.effective_allocation_pair_grid() == exp_alloc_grid
        assert cfg.experts.sequential_quant_path is exp_seq_q

        captured_p1: dict[int, dict[str, dict[Any, np.ndarray]]] = {}

        def _spy_quant(
            l_idx: int,
            *args: Any,
            _cap: dict[int, dict[str, dict[Any, np.ndarray]]] = captured_p1,
            **kwargs: Any,
        ) -> dict[str, Any]:
            res = orig_quant(l_idx, *args, **kwargs)
            _cap[int(l_idx)] = {
                "words": {k: np.asarray(v).copy() for k, v in res["words_l"].items()},
                "suh": {k: np.asarray(v).copy() for k, v in res["suh_store"].items()},
                "svh": {k: np.asarray(v).copy() for k, v in res["svh_store"].items()},
            }
            return res

        out_r1 = cand_root / f"{arm_name}_r1"
        out_r2 = cand_root / f"{arm_name}_r2"
        out_p1 = cand_root / f"{arm_name}_p1"

        with (
            mock.patch.object(trellis, "build_quants_w15_wave1", side_effect=build_fast_w15_quants),
            mock.patch.object(calib, "select_calib_sequences_domain_ordered", return_value=cal_ret),
            mock.patch.object(
                capture, "validate_text_config", side_effect=lambda raw: raw["text_config"]
            ),
        ):
            with mock.patch.object(experts, "quantize_layer_experts_wave3", side_effect=_spy_quant):
                buf1 = io.StringIO()
                with redirect_stdout(buf1):
                    rc1 = cli.main(
                        [
                            "run",
                            "--config",
                            str(cfg_p),
                            "--site",
                            str(site_p),
                            "--out-dir",
                            str(out_r1),
                            "--stage",
                            "experts",
                            "--force",
                        ]
                    )
            assert rc1 == 0
            out_json_1 = json.loads(buf1.getvalue())
            assert out_json_1["ok"] is True
            assert out_json_1["total_units"] == 2 * u_ref

            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = cli.main(
                    [
                        "run",
                        "--config",
                        str(cfg_p),
                        "--site",
                        str(site_p),
                        "--out-dir",
                        str(out_r2),
                        "--stage",
                        "experts",
                        "--force",
                    ]
                )
            assert rc2 == 0

            buf_p1 = io.StringIO()
            with redirect_stdout(buf_p1):
                rc_p1 = cli.main(
                    [
                        "run",
                        "--config",
                        str(cfg_p),
                        "--site",
                        str(site_p),
                        "--out-dir",
                        str(out_p1),
                        "--stage",
                        "experts",
                        "--layers",
                        "0,1",
                        "--stop-after",
                        "pass1",
                        "--force",
                    ]
                )
            assert rc_p1 == 0
            p1_cli_out = json.loads(buf_p1.getvalue())
            assert p1_cli_out["stop_after"] == "pass1"
            assert p1_cli_out["total_units"] == 2 * p1_units

        arm_r1 = out_r1 / "arms" / arm_name
        arm_r2 = out_r2 / "arms" / arm_name
        arm_p1 = out_p1 / "arms" / arm_name
        assert not (arm_r1 / "_cross_layer_stage").exists()
        assert not (arm_p1 / "_cross_layer_stage").exists()

        p1_sum = json.loads((arm_p1 / "quant_experts_summary.json").read_text(encoding="utf-8"))
        assert p1_sum["selected_layers"] is None
        assert p1_sum["pair_grid"] == exp_p1_grid
        assert "cross_layer" not in p1_sum

        r1_sum = json.loads((arm_r1 / "quant_experts_summary.json").read_text(encoding="utf-8"))
        assert r1_sum["pair_grid"] == exp_alloc_grid
        assert r1_sum["total_units"] == 2 * u_ref
        cl_sum = r1_sum["cross_layer"]
        assert cl_sum["pair_grid"] == exp_alloc_grid
        assert cl_sum["pool_misses"] == 0
        assert sum(cl_sum["units_by_layer"]) == 2 * u_ref

        exp_p1_pairs = mckp.pair_grid_def(exp_p1_grid)[0]
        exp_alloc_pairs = set(mckp.pair_grid_def(exp_alloc_grid)[0])
        pur_tuples = tuple((g, int(lo), int(hi), int(st)) for g, lo, hi, st in pool_u_range)

        for l_idx in (0, 1):
            c_r1 = arm_r1 / "mckp_costs" / f"mckp_costs_L{l_idx:02d}.npz"
            c_r2 = arm_r2 / "mckp_costs" / f"mckp_costs_L{l_idx:02d}.npz"
            c_p1 = arm_p1 / "mckp_costs" / f"mckp_costs_L{l_idx:02d}.npz"
            assert compare_npz_members_bitwise(c_r1, c_r2) == []
            assert compare_npz_members_bitwise(c_r1, c_p1) == []

            with np.load(c_r1, allow_pickle=False) as cz:
                got_cost_pairs = tuple((int(r[0]), int(r[1])) for r in np.asarray(cz["pairs"]))
                assert got_cost_pairs == exp_p1_pairs
                orig_full = mckp.combine_costs(
                    cz["e_in"], cz["e_ood"], float(cz["sig_in"]), float(cz["sig_ood"]), lam_ood=0.25
                )
            env_comps = mckp.envelope_mask(
                orig_full, exp_p1_pairs, pur_tuples, units_run=p1_units, max_groups=8
            )
            env_sets = {k: set(v) for k, v in env_comps.items()}

            k_r1 = arm_r1 / "codes" / f"codes_L{l_idx:02d}.npz"
            k_r2 = arm_r2 / "codes" / f"codes_L{l_idx:02d}.npz"
            k_p1 = arm_p1 / "codes" / f"codes_L{l_idx:02d}.npz"
            assert compare_npz_members_bitwise(k_r1, k_r2) == []

            per_exp_p2 = _unpack_codes_per_expert(k_r1)
            per_exp_p1 = _unpack_codes_per_expert(k_p1)
            assert len(per_exp_p2) == 8
            chosen_pairs = [(per_exp_p2[e]["k_gu"], per_exp_p2[e]["k_d"]) for e in range(8)]
            assert all(p in exp_alloc_pairs for p in chosen_pairs)
            used_u = sum(2 * kg + kd for kg, kd in chosen_pairs)
            assert used_u == int(cl_sum["units_by_layer"][l_idx])
            assert int(cl_sum["u_min"]) <= used_u <= int(cl_sum["u_max"])
            assert len(set(chosen_pairs)) <= 8
            for e_idx, (kg, kd) in enumerate(chosen_pairs):
                assert e_idx in env_sets.get(f"gu{kg}", set())
                assert e_idx in env_sets.get(f"d{kd}", set())

            cap = captured_p1[l_idx]
            for e_idx, (kg, kd) in enumerate(chosen_pairs):
                rec2 = per_exp_p2[e_idx]
                for nm, k_rate in (("g", kg), ("u", kg), ("d", kd)):
                    assert (
                        rec2[f"{nm}_words"]
                        == np.asarray(cap["words"][(nm, k_rate)][e_idx]).tobytes()
                    )
                    assert (
                        rec2[f"{nm}_suh"] == np.asarray(cap["suh"][(nm, k_rate)][e_idx]).tobytes()
                    )
                    assert (
                        rec2[f"{nm}_svh"] == np.asarray(cap["svh"][(nm, k_rate)][e_idx]).tobytes()
                    )
                rec1 = per_exp_p1[e_idx]
                if rec1["k_gu"] == kg:
                    for nm in ("g", "u"):
                        for part in ("words", "suh", "svh"):
                            assert rec2[f"{nm}_{part}"] == rec1[f"{nm}_{part}"]
                if rec1["k_d"] == kd:
                    for part in ("words", "suh", "svh"):
                        assert rec2[f"d_{part}"] == rec1[f"d_{part}"]

            m_r1 = json.loads(
                (arm_r1 / "marks" / f"done_L{l_idx:02d}.json").read_text(encoding="utf-8")
            )
            m_p1 = json.loads(
                (arm_p1 / "marks" / f"done_L{l_idx:02d}.json").read_text(encoding="utf-8")
            )
            assert m_r1["decode_roundtrip_0ulp"] is True
            assert m_p1["decode_roundtrip_0ulp"] is True
            assert m_p1["used_units"] == p1_units


def test_end_to_end_2layer_inline_qe01_qe02b_and_guards(tmp_path: Path) -> None:
    """Inline QE-01 (envelope & 'none'), inline QE-02b (BF16 & seq 2-pass staging), and CUDA guard."""
    torch = require_torch()
    world = build_experts_2layer_world(tmp_path, seed=20261209)
    cal_override = (world["seqs"], world["offs"], world["cal_audit"])
    g_b = "grid_9pair_gu2to4_dn2to4"

    # 1. Inline QE-01 with envelope via experts.run_quant_experts_inprocess alias.
    alloc_qe01 = {
        "mode": "inline",
        "cost": {
            "cost_mode": "robust",
            "gamma": 0.35,
            "lam_rob": 1.0,
            "pen2": 2.0,
            "n_floor": 16.0,
        },
        "envelope": {"pool_u_range": [[g_b, 68, 76, 4]], "units_run": 72, "lam_ood": 0.25},
    }
    cfg_qe01 = make_experts_recipe(
        world, tmp_path, name="synth_qe01", pair_grid=g_b, units_per_layer=72, allocation=alloc_qe01
    )
    out_qe01 = tmp_path / "cand_root" / "qe01_run"
    with mock.patch.object(trellis, "build_quants_w15_wave1", side_effect=build_fast_w15_quants):
        rep_qe01 = experts.run_quant_experts_inprocess(
            cfg_qe01,
            out_dir=out_qe01,
            layers=(0, 1),
            force=True,
            acquire_lock=True,
            calib_override=cal_override,
            validate_35b_geometry=False,
            viterbi_backend="oracle",
            run_cuda_gate0=False,
        )
    arm_qe01 = out_qe01 / "arms" / "synth_qe01"
    for l_idx in (0, 1):
        lp_ref = mckp.allocate_layer(
            arm_qe01 / "mckp_costs" / f"mckp_costs_L{l_idx:02d}.npz",
            g_b,
            72,
            cost=mckp.CostSpec(cost_mode="robust", gamma=0.35, lam_rob=1.0, pen2=2.0, n_floor=16.0),
            envelope=mckp.EnvelopeSpec(
                pool_u_range=((g_b, 68, 76, 4),), units_run=72, lam_ood=0.25
            ),
        )
        with np.load(arm_qe01 / "codes" / f"codes_L{l_idx:02d}.npz", allow_pickle=False) as cz:
            got_choices = list(zip(cz["rate_gu"].tolist(), cz["rate_dn"].tolist(), strict=True))
        assert got_choices == lp_ref.choices
        assert rep_qe01["layers"][f"L{l_idx:02d}"]["opt_mckp_cost"] == round(lp_ref.opt_cost, 6)
        mark = json.loads(
            (arm_qe01 / "marks" / f"done_L{l_idx:02d}.json").read_text(encoding="utf-8")
        )
        assert mark["decode_roundtrip_0ulp"] is True
        assert mark["allocation_cost_mode"] == "robust"

    # 2. Inline QE-01 with explicit "envelope": "none" -> masked_entries == 0.
    alloc_none = {
        "mode": "inline",
        "cost": {
            "cost_mode": "robust",
            "gamma": 0.35,
            "lam_rob": 1.0,
            "pen2": 2.0,
            "n_floor": 16.0,
        },
        "envelope": "none",
    }
    cfg_none = make_experts_recipe(
        world,
        tmp_path,
        name="synth_qe01_none",
        pair_grid=g_b,
        units_per_layer=72,
        allocation=alloc_none,
    )
    out_none = tmp_path / "cand_root" / "qe01_none_run"
    with mock.patch.object(trellis, "build_quants_w15_wave1", side_effect=build_fast_w15_quants):
        driver.run_experts(
            cfg_none,
            out_dir=out_none,
            layers=(0,),
            force=True,
            acquire_lock=True,
            calib_override=cal_override,
            validate_35b_geometry=False,
            viterbi_backend="oracle",
            run_cuda_gate0=False,
        )
    mark_none = json.loads(
        (out_none / "arms" / "synth_qe01_none" / "marks" / "done_L00.json").read_text(
            encoding="utf-8"
        )
    )
    assert mark_none["allocation_masked_entries"] == 0

    # 3. Inline QE-02b cross-layer (BF16 & sequential_quant_path=True).
    alloc_qe02b = {
        "mode": "inline",
        "cost": {
            "cost_mode": "robust",
            "gamma": 0.35,
            "lam_rob": 1.0,
            "pen2": 2.0,
            "n_floor": 16.0,
        },
        "envelope": {"pool_u_range": [[g_b, 68, 76, 4]], "units_run": 72, "lam_ood": 0.25},
        "cross_layer": {
            "kind": "qe02b_fisher",
            "fisher_summary_json": str(world["fisher_summary"]),
            "u_ref": 72,
            "u_step": 4,
            "u_min": 68,
            "u_max": 76,
            "total_units": 144,
            "headroom_frac": 0.5,
            "curv_transform": "linear",
        },
    }
    for tag, use_seq in (("qe02b", False), ("seq_qe02b", True)):
        cfg_cl = make_experts_recipe(
            world,
            tmp_path,
            name=f"synth_{tag}",
            pair_grid=g_b,
            units_per_layer=72,
            sequential_quant_path=use_seq,
            allocation=alloc_qe02b,
        )
        out_cl = tmp_path / "cand_root" / f"{tag}_run"
        with mock.patch.object(
            trellis, "build_quants_w15_wave1", side_effect=build_fast_w15_quants
        ):
            rep_cl = driver.run_experts(
                cfg_cl,
                out_dir=out_cl,
                layers=None,
                force=True,
                acquire_lock=True,
                calib_override=cal_override,
                validate_35b_geometry=False,
                viterbi_backend="oracle",
                run_cuda_gate0=False,
            )
        arm_cl = out_cl / "arms" / f"synth_{tag}"
        assert not (arm_cl / "_cross_layer_stage").exists()
        assert bool(rep_cl["sequential_quant_path"]) is use_seq
        cl_ref = mckp.allocate_cross_layer_qe02b(
            arm_cl / "mckp_costs",
            2,
            g_b,
            mckp.CrossLayerSpec(
                kind="qe02b_fisher",
                fisher_summary_json=world["fisher_summary"],
                u_ref=72,
                u_step=4,
                u_min=68,
                u_max=76,
                total_units=144,
                headroom_frac=0.5,
                curv_transform="linear",
            ),
            cost=mckp.CostSpec(cost_mode="robust", gamma=0.35, lam_rob=1.0, pen2=2.0, n_floor=16.0),
            envelope=mckp.EnvelopeSpec(
                pool_u_range=((g_b, 68, 76, 4),), units_run=72, lam_ood=0.25
            ),
            allowed_read_roots=(tmp_path,),
        )
        assert rep_cl["cross_layer"]["units_by_layer"] == cl_ref.units_by_layer
        assert rep_cl["total_units"] == 144
        for l_idx in (0, 1):
            lp_s, _ = cl_ref.layers[l_idx]
            with np.load(arm_cl / "codes" / f"codes_L{l_idx:02d}.npz", allow_pickle=False) as cz:
                got_choices = list(zip(cz["rate_gu"].tolist(), cz["rate_dn"].tolist(), strict=True))
            assert got_choices == lp_s.choices
            mark = json.loads(
                (arm_cl / "marks" / f"done_L{l_idx:02d}.json").read_text(encoding="utf-8")
            )
            assert mark["decode_roundtrip_0ulp"] is True
            assert bool(mark["sequential_quant_path"]) is use_seq
            assert mark["allocation_cross_layer_kind"] == "qe02b_fisher"

    # 4. CUDA unavailability fails closed under site lock.
    cfg_cuda = make_experts_recipe(
        world, tmp_path, name="synth_cuda_fail", pair_grid=g_b, units_per_layer=72, device="cuda"
    )
    with (
        mock.patch.object(driver_env_lock, "query_gpu_vram_used_mib", return_value=128.0),
        mock.patch.object(torch.cuda, "is_available", return_value=False),
        pytest.raises(RuntimeError, match="CUDA is not available"),
    ):
        driver.run_experts(
            cfg_cuda,
            out_dir=tmp_path / "cand_root" / "cuda_fail",
            layers=(0,),
            force=True,
            acquire_lock=True,
            calib_override=cal_override,
            validate_35b_geometry=False,
        )


def test_run_experts_save_pool_feeds_run_repack(tmp_path: Path) -> None:
    """run_experts(save_pool=True) writes verifiable pools, validates them on resume, and feeds run_repack."""
    world = build_experts_2layer_world(tmp_path, seed=20261599)
    cal_override = (world["seqs"], world["offs"], world["cal_audit"])
    g_b = "grid_9pair_gu2to4_dn2to4"
    cfg_exp = make_experts_recipe(
        world,
        tmp_path,
        name="synth_pool_src",
        pair_grid=g_b,
        units_per_layer=72,
        sequential_quant_path=False,
        device="cpu",
    )
    out_exp = tmp_path / "cand_root" / "pool_src_run"
    with (
        mock.patch.object(trellis, "build_quants_w15_wave1", side_effect=build_fast_w15_quants),
        mock.patch.object(
            capture, "validate_text_config", side_effect=lambda raw: raw["text_config"]
        ),
    ):
        rep1 = driver.run_experts(
            cfg_exp,
            out_dir=out_exp,
            layers=(0, 1),
            force=True,
            calib_override=cal_override,
            validate_35b_geometry=False,
            viterbi_backend="oracle",
            run_cuda_gate0=False,
            save_pool=True,
        )
    arm_src = out_exp / "arms" / "synth_pool_src"
    pool_dir = arm_src / "pool"
    assert rep1["pool_dir"] == str(pool_dir)
    for l_idx in (0, 1):
        assert (pool_dir / f"pool_L{l_idx:02d}.json").is_file()
        assert (pool_dir / f"pool_L{l_idx:02d}.npz").is_file()

    # Resume with intact pool skips re-quantizing; removing pool_L01.npz forces re-quantize of L01.
    with (
        mock.patch.object(trellis, "build_quants_w15_wave1", side_effect=build_fast_w15_quants),
        mock.patch.object(
            capture, "validate_text_config", side_effect=lambda raw: raw["text_config"]
        ),
    ):
        rep_resumed = driver.run_experts(
            cfg_exp,
            out_dir=out_exp,
            layers=(0, 1),
            force=False,
            calib_override=cal_override,
            validate_35b_geometry=False,
            viterbi_backend="oracle",
            run_cuda_gate0=False,
            save_pool=True,
        )
    assert rep_resumed["layers"]["L00"]["resumed"] is True
    assert rep_resumed["layers"]["L01"]["resumed"] is True

    (pool_dir / "pool_L01.npz").unlink()
    with (
        mock.patch.object(trellis, "build_quants_w15_wave1", side_effect=build_fast_w15_quants),
        mock.patch.object(
            capture, "validate_text_config", side_effect=lambda raw: raw["text_config"]
        ),
    ):
        rep_heal = driver.run_experts(
            cfg_exp,
            out_dir=out_exp,
            layers=(0, 1),
            force=False,
            calib_override=cal_override,
            validate_35b_geometry=False,
            viterbi_backend="oracle",
            run_cuda_gate0=False,
            save_pool=True,
        )
    assert rep_heal["layers"]["L00"]["resumed"] is True
    assert rep_heal["layers"]["L01"]["resumed"] is False
    assert (pool_dir / "pool_L01.npz").is_file()

    # Repack directly from the saved pool (source under read-only root, output in separate candidate root).
    repack_cand = tmp_path / "repack_cand"
    repack_cand.mkdir(parents=True, exist_ok=True)
    repack_raw = cfg_exp.to_dict()
    repack_raw["name"] = "synth_pool_repacked"
    repack_raw["launch"]["candidate_root"] = str(repack_cand)
    repack_raw["allocation"] = {
        "mode": "repack",
        "source": str(arm_src),
        "pool_mask": True,
        "cost": {
            "cost_mode": "robust",
            "gamma": 0.35,
            "lam_rob": 1.0,
            "pen2": 2.0,
            "n_floor": 16.0,
        },
    }
    site_repack = config.SiteProfile(
        name="pool_repack_site",
        vars=(),
        allowed_read_roots=(str(tmp_path),),
        allowed_write_roots=(str(repack_cand),),
        allowed_cache_roots=cfg_exp.site_allowed_cache_roots,
        allowed_lock_paths=cfg_exp.site_allowed_lock_paths,
        forbidden_write_roots=(str(arm_src),),
    )
    cfg_repack = config.parse_config(repack_raw, site=site_repack)
    rep_repack = driver.run_repack(
        cfg_repack,
        out_dir=repack_cand / "repack_out",
        layers=(0, 1),
        dry_run=False,
        run_cuda_gate0=False,
    )
    assert rep_repack["pool_dir"] == str(pool_dir)
    for l_idx in (0, 1):
        assert (
            repack_cand
            / "repack_out"
            / "arms"
            / "synth_pool_repacked"
            / "codes"
            / f"codes_L{l_idx:02d}.npz"
        ).is_file()
